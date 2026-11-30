"""Prepare, but do not run, the STANDARDIZED modern-XML matched companion of upstream MAHLERAN_inputs REMO (pinned
snapshot ddb77c22945357c7978b6d9710c1676cbd2159bc) for the existing benchmarks/phase7/run_mahleran.py and the existing
strict MAPLE-SYRUP importer (cases/remo_companion/recipe.yaml).

Qualification scope: REMO's supplied TERRAIN (topo), RAINFALL EVENT (pluieap16h13.dat), RAINFALL MASK (arm), PAVEMENT
(pave, all 0) and VEGETATION (veget, all 0), with the audited Plot1 (Laurap1, v1.2.3) hydrology / friction / sediment
coefficients exactly as the other companions. It is NOT a reproduction of the original REMO ncf_input.dat calibration
(no reader for that pre-1.01.4 format exists; its numeric rows are inventoried and never migrated) and NOT a field
validation. Fixed elevation and routing (update_topography n, method 5), dt 1 s, event runtype (no ET / interstorm /
vegetation dynamics), no direct dry splash (inherited corrected build), rain-assisted wet detachment retained.
stormlength 3000 s = the supplied rain record span = DAT row 24; a common window, NOT a flow-complete claim.

Grain composition: REMO supplies no grain maps. ncf_input.dat row 32 holds six numbers (0.05 0.75 0.20 0 0 0) in the
slot where the commented v1.01.4 DATs hold the six phi map names, followed by a six-value all-zero row in the
`ps_init_sd` slot. That structural alignment is recorded (`audit_remo_dat`) but is NOT a verified decoding, so the
composition is an EXPLICIT REQUIRED benchmark assumption (`--grain-fractions` SIX values, closed to 1e-12, zeros allowed),
written as six uniform maps read by BOTH models; whether it equals the row-32 candidate is recorded, nothing more.

Format conversion (both models read the SAME converted files): each IDRISI pair (`.doc` ASCII metadata + `.img` ASCII
one value per record) is checked (data type real, file type ascii, 22 rows x 11 columns, resolution 0.5 m, plane/m,
declared min/max value vs data) BEFORE anything is written, then written as ESRI ASCII: six header records then 22
records of 11 value tokens, the .img tokens VERBATIM in their north-first row-major order (no smoothing, rotation,
filling, resampling or reprinting). DOC extents (X -0.5..4.5, Y -0.5..10.0) span (n - 1) x resolution, i.e. they are
CELL-CENTRE extents (count x resolution would be 5.5 x 11.0 m); the implied lower-left corner is (-0.75, -0.75) m. The
ESRI header uses a translated local frame with its lower-left corner at (0, 0) (pure +0.75 m translation, recorded);
neither model uses absolute coordinates. Header nodata -9999 marks the arm ring (-9999.000 tokens, verbatim).

Edits to the pinned Plot1 root mahleran_input.xml (anything else refused): POSIX folders (./Input/REMO/);
finalInfiltrationRateDistribution deterministic; dem, rainfall_data, rainfall-scaling_map, pavement_map,
vegetation-cover_map -> the converted REMO files; final_infiltration_map -> converted infil (referenced only, inactive);
initial_soil-moisture_map -> "" (REMO has none; inactive); saturated_soil-moisture_map -> Plot1's uniform theta_sat
token on the REMO grid (derived); surface-type_map -> derived all-type-1; phi_1..phi_6 -> the six uniform maps;
stormlength 5400.0 -> 3000.0. Every other setting/coefficient is unchanged and verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_companion as PC  # noqa: E402  (accepted: old-archive verification, native rainfall format)
import prepare_p1 as P1  # noqa: E402  (accepted: pins, corrected builds, LF, XML flatten, inventory)
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

CASE = "REMO"
MANIFEST_SCHEMA = "syrup.remo_companion_manifest.v1"
SNAPSHOT_ROOT = P1.SYRUP_ROOT / "cases/mahleran_inputs/snapshots/ddb77c229453"
DEFAULT_SOURCE = SNAPSHOT_ROOT / "source"
DEFAULT_MANIFEST = SNAPSHOT_ROOT / "source_manifest.json"
UPSTREAM_COMMIT = "ddb77c22945357c7978b6d9710c1676cbd2159bc"
UPSTREAM_TREE = "e8f2d48c9861fb1d5f73009ecdc88a409d663759"
SNAPSHOT_FILE_COUNT, SNAPSHOT_EXPANDED_BYTES, REMO_FILE_COUNT = 1728, 205529849, 360
SNAPSHOT_ARCHIVE_SHA256 = "956e833b2bac4deafaf430dec75b55592b643b801406ac06b4b73960cb6cf1af"
# Independently rehashed by Codex after checking all 1728 raw files against SHA256 and Git blob SHA1.
MANIFEST_SHA256 = "267ea48c4512b9b6e3bc568a5c605a057f83167cced3c08924ebcfc1645cb720"
# Every REMO original used (bytes, sha256, git blob SHA-1), transcribed from the snapshot manifest and enforced against it.
RAW_INPUTS = {
    "arm.doc": (1184, "8e78227c7808539cfe0777fe600b4c77189a41d049019682340604efcacdc46e",
                "cb2b26e00f14b871f9a4f560b552e2f7751fc936"),
    "arm.img": (4114, "6984a2cd86f1bdc3452d119d73982f525c4947fff02948df5e65ac3358f237b8",
                "0b90dd8777e768e7d75986d07900d232f948753c"),
    "infil.doc": (1168, "100620e52b5b986b912a945e73d950c5dedb86ac923da860c64c306535e6c7fe",
                  "cfe637831cb81e666014eed5092624d895c6d1ac"),
    "infil.img": (4114, "2347756b5db1610c3fbafc2c9ca9877e6684ca8639c6a447516bbe33e94b7e28",
                  "fae09130adb74eee43f35cd764585546583e5f33"),
    "ncf_input.dat": (608, "8b69281ddbb30dab27110063c645228054bdf909c4cda502cfb0b2ec9add7eba",
                      "b9f86fab2564a7a28443a3362993c9ad4e138380"),
    "pave.doc": (1172, "88d24c36d27edf9a0c906852bbdb74c7c9a8b31ff56ddd9d86e1643ab38ef5e8",
                 "55a623bda552ea9c481edbc3c09017164f96d171"),
    "pave.img": (4114, "fde13d2718e3fc6e5d342d08464b131eca32acdf524d916d788bc426cc427cea",
                 "8c3f99cf8248bed6e48416f82dea1aab700425ed"),
    "pluieap16h13.dat": (732, "5902967f557c6e0d46886ec5e6364560157215d72f839745d3d815789311fbfc",
                         "444efd508db9b2861df197794f3a9e157ebd2094"),
    "topo.doc": (654, "8c9f4c6d76799bf176bd482e4a0dc84da43b67dcae1d25d33b9d9ded2b492e96",
                 "af91e2db5c80f4d883316c70eca4e878a9fe0104"),
    "topo.img": (4114, "3df5b0ce6d676468388057636f6a9737b97301ca9b211817e2e457b6b19a4ed1",
                 "5e57718a6fdd976d4d06f42281f0f02607aa28fa"),
    "veget.doc": (1172, "88d24c36d27edf9a0c906852bbdb74c7c9a8b31ff56ddd9d86e1643ab38ef5e8",
                  "55a623bda552ea9c481edbc3c09017164f96d171"),
    "veget.img": (4114, "fde13d2718e3fc6e5d342d08464b131eca32acdf524d916d788bc426cc427cea",
                  "8c3f99cf8248bed6e48416f82dea1aab700425ed"),
}

NROWS, NCOLS, CELLSIZE = 22, 11, 0.5
N_INTERIOR, N_RING = (NROWS - 2) * (NCOLS - 2), 2 * NCOLS + 2 * (NROWS - 2)
NODATA = -9999.0
ESRI_HEADER = (f"ncols         {NCOLS}", f"nrows         {NROWS}", "xllcorner     0.0", "yllcorner     0.0",
               f"cellsize      {CELLSIZE}", "nodata_value  -9999")
STORMLENGTH_S, STORMLENGTH_TOKEN = 3000.0, "3000.0"
RAIN = "pluieap16h13.dat"
RAIN_START, RAIN_END = "16:13:43.00", "17:03:43.00"
DAT = "ncf_input.dat"
DAT_NAME_LINES = ("topo", "veget", RAIN, "infil", "arm", "pave", "veget")
# IDRISI stem -> (converted ESRI file, XML map element or None, value rule)
MAPS = {
    "topo": ("remo_topo.asc", "dem", "valid_everywhere"),
    "arm": ("remo_arm.asc", "rainfall-scaling_map", "interior_one_ring_nodata"),
    "pave": ("remo_pave.asc", "pavement_map", "all_zero"),
    "veget": ("remo_veget.asc", "vegetation-cover_map", "all_zero"),
    "infil": ("remo_infil.asc", "final_infiltration_map", "positive_inactive"),
}
DEM, RM, PAVE, VEG, KSAT_REF = (MAPS[s][0] for s in ("topo", "arm", "pave", "veget", "infil"))
THETA, STYPE = "remo_thetasat_plot1_const.asc", "remo_surface_type_1.asc"
PHI = tuple(f"remo_phi{k}_const.asc" for k in range(1, 7))
THETA_SOURCE_CASE, THETA_SOURCE = "input_p1", "thetasat39.asc"
ABBOTT_CASE = "Test2_Abbott_300700"
ABBOTT_NCF, ABBOTT_DAT = "ncf_input_Abbott_300700_MAHLERAN V1_01.dat", "mahleran_input.dat"
FRACTION_CLOSURE_TOL = 1.0e-12
QUALIFICATION = ("standardized modern-XML matched companion: REMO terrain, rainfall, rainfall mask, pavement and zero "
                 "vegetation with Plot1 (Laurap1) hydrology/friction/sediment coefficients and an EXPLICIT uniform "
                 "six-class grain-composition benchmark assumption; REMO ncf_input.dat calibration NOT represented; "
                 "not an original-calibration reproduction or field validation")
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_FRACTION = re.compile(r"^(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def _secs(hhmmss: str) -> float:
    h, m, s = hhmmss.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


# ----------------------------------------------------------------------------- snapshot identity
def verify_snapshot(source: Path, manifest_path: Path) -> dict:
    """Bind the pinned snapshot manifest, then EVERY file of its REMO folder (membership, size, SHA-256, git blob SHA-1;
    no extra, missing or symlinked entry), then the pinned records of every REMO original used."""
    _require(re.fullmatch(r"[0-9a-f]{64}", MANIFEST_SHA256) is not None,
             "the snapshot manifest SHA-256 pin (prepare_remo.MANIFEST_SHA256) is not set; Root must pin "
             "sha256(source_manifest.json) before any preparation or check")
    raw = Path(manifest_path).read_bytes()
    _require(sha(raw) == MANIFEST_SHA256, f"snapshot manifest {manifest_path} hash differs from the pin")
    m = json.loads(raw)
    for key, want in (("repository", PC.UPSTREAM_REPOSITORY), ("commit", UPSTREAM_COMMIT), ("tree", UPSTREAM_TREE),
                      ("file_count", SNAPSHOT_FILE_COUNT), ("expanded_bytes", SNAPSHOT_EXPANDED_BYTES),
                      ("archive_sha256", SNAPSHOT_ARCHIVE_SHA256)):
        _require(m.get(key) == want, f"snapshot manifest {key} is {m.get(key)!r}, not the pinned {want!r}")
    _require(len(m["files"]) == SNAPSHOT_FILE_COUNT, "snapshot manifest file list is not the pinned 1728 files")
    folder = Path(source) / CASE
    _require(folder.is_dir() and not folder.is_symlink(), f"snapshot folder {folder} missing or a symlink")
    listed = {k[len(CASE) + 1:]: v for k, v in m["files"].items() if k.startswith(CASE + "/")}
    _require(len(listed) == REMO_FILE_COUNT, f"manifest lists {len(listed)} {CASE} files, not {REMO_FILE_COUNT}")
    entries = list(folder.rglob("*"))
    _require(not any(p.is_symlink() for p in entries), f"snapshot {CASE} holds a symlink; refusing")
    present = {p.relative_to(folder).as_posix() for p in entries if p.is_file()}
    _require(present == set(listed), f"snapshot {CASE} files differ from manifest: extra {sorted(present - set(listed))}, "
                                     f"missing {sorted(set(listed) - present)}")
    for name, rec in sorted(listed.items()):
        data = (folder / name).read_bytes()
        _require(len(data) == rec["bytes"] and sha(data) == rec["sha256"] and _git_blob_sha1(data) == rec["git_blob_sha1"],
                 f"snapshot {CASE}/{name} changed")
    for name, pin in RAW_INPUTS.items():
        rec = listed.get(name)
        _require(rec is not None and (rec["bytes"], rec["sha256"], rec["git_blob_sha1"]) == pin,
                 f"manifest record of {CASE}/{name} differs from the pinned raw input")
    return listed


def _raw(source: Path, name: str) -> tuple[bytes, dict]:
    _require(name in RAW_INPUTS, f"{name} is not a pinned REMO original")
    data = (Path(source) / CASE / name).read_bytes()
    n, digest, blob = RAW_INPUTS[name]
    _require((len(data), sha(data), _git_blob_sha1(data)) == (n, digest, blob), f"snapshot {CASE}/{name} changed")
    return data, {"repository": PC.UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT, "path": f"{CASE}/{name}",
                  "bytes": n, "sha256": digest, "git_blob_sha1": blob}


# ----------------------------------------------------------------------------- IDRISI ASCII -> ESRI ASCII
def parse_doc(name: str, data: bytes) -> dict:
    """IDRISI ASCII `.doc` metadata ('key : value' records). Strict on the fields the conversion depends on."""
    text = P1.lf_normalize(name, data).decode("ascii")
    fields, lineage = {}, []
    for line in text.split("\n"):
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        _require(sep == ":", f"{name}: record {line!r} is not 'key : value'")
        key, value = key.strip().lower(), value.strip()
        if key == "lineage":
            lineage.append(value)
            continue
        _require(key not in fields, f"{name}: duplicate key {key!r}")
        fields[key] = value
    for key, want in (("data type", "real"), ("file type", "ascii"), ("ref. system", "plane"), ("ref. units", "m"),
                      ("flag value", "none")):
        _require(fields.get(key, "").lower() == want, f"{name}: {key} is {fields.get(key)!r}, not {want!r}")
    try:
        rows, cols = int(fields["rows"]), int(fields["columns"])
        res, unit = float(fields["resolution"]), float(fields["unit dist."])
        extents = {k: float(fields[k]) for k in ("min. x", "max. x", "min. y", "max. y")}
        float(fields["min. value"]), float(fields["max. value"])
    except (KeyError, ValueError) as exc:
        raise PrepareError(f"{name}: missing or non-numeric geometry/value field ({exc})") from None
    _require((rows, cols) == (NROWS, NCOLS), f"{name}: {rows} rows x {cols} columns, not REMO's {NROWS} x {NCOLS}")
    _require(res == CELLSIZE and unit == 1.0, f"{name}: resolution {res} / unit dist. {unit} is not 0.5 m / 1")
    return {"fields": fields, "lineage": lineage, "rows": rows, "cols": cols, "resolution": res, "extents": extents}


def doc_geometry(name: str, doc: dict) -> dict:
    """The declared 0.5 m is kept. DOC min/max extents must span (n - 1) x resolution: cell-CENTRE extents."""
    e, res = doc["extents"], doc["resolution"]
    span_x, span_y = e["max. x"] - e["min. x"], e["max. y"] - e["min. y"]
    _require(math.isclose(span_x, (doc["cols"] - 1) * res, abs_tol=1e-9)
             and math.isclose(span_y, (doc["rows"] - 1) * res, abs_tol=1e-9),
             f"{name}: DOC extents span {span_x} x {span_y} m, which is not the audited cell-centre pattern "
             f"({(doc['cols'] - 1) * res} x {(doc['rows'] - 1) * res} m); refusing to guess an origin")
    return {"declared_extents_m": e, "resolution_m": res, "rows": doc["rows"], "cols": doc["cols"],
            "declared_span_m": [span_x, span_y], "count_times_resolution_m": [doc["cols"] * res, doc["rows"] * res],
            "interpretation": "cell-centre extents (span == (n - 1) x resolution)",
            "implied_source_lower_left_corner_m": [e["min. x"] - res / 2.0, e["min. y"] - res / 2.0]}


def parse_img(name: str, data: bytes) -> list[str]:
    """IDRISI ASCII `.img`: exactly rows x cols plain numeric tokens, ONE per record (the supplied layout), returned
    verbatim in file order (north-first, row-major). No reshaping guess: any other layout is refused."""
    text = P1.lf_normalize(name, data).decode("ascii")
    records = [ln for ln in text.split("\n") if ln.strip()]
    tokens = text.split()
    _require(len(tokens) == NROWS * NCOLS, f"{name}: {len(tokens)} values, the DOC declares {NROWS} x {NCOLS}")
    _require(len(records) == len(tokens), f"{name}: not one value per record; refusing to guess a layout")
    for t in tokens:
        _require(_NUMBER.match(t) is not None and math.isfinite(float(t)), f"{name}: value {t!r} is not a plain number")
    return tokens


def _declared_matches(token: str, actual: float) -> bool:
    """A DOC min/max printed with d decimals agrees with the data to half a unit of its last decimal."""
    decimals = len(token.split(".", 1)[1]) if "." in token else 0
    return abs(float(token) - actual) <= 0.5 * 10.0 ** -decimals + 1e-12


def esri_bytes(tokens: list[str]) -> bytes:
    _require(len(tokens) == NROWS * NCOLS, "internal error: token count")
    rows = [" ".join(tokens[r * NCOLS:(r + 1) * NCOLS]) for r in range(NROWS)]
    return ("\n".join(list(ESRI_HEADER) + rows) + "\n").encode("ascii")


def esri_tokens(name: str, data: bytes) -> list[str]:
    """Body tokens of a converted file, through the accepted strict reader first (six header records, nrows x ncols)."""
    header, nrows, ncols, _ = P1.read_ascii_grid(name, data)
    _require((nrows, ncols) == (NROWS, NCOLS), f"{name}: written grid is not {NROWS} x {NCOLS}")
    return [t for ln in data.decode("ascii").split("\n")[6:6 + nrows] for t in ln.split()]


def _interior(i: int) -> bool:
    return 0 < i // NCOLS < NROWS - 1 and 0 < i % NCOLS < NCOLS - 1


def check_values(stem: str, rule: str, tokens: list[str]) -> dict:
    v = [float(t) for t in tokens]
    if rule == "valid_everywhere":
        _require(all(x > -9998.0 for x in v), f"{stem}: terrain holds a missing-value marker; no fill is invented")
    elif rule == "interior_one_ring_nodata":
        _require(all(x == 1.0 for i, x in enumerate(v) if _interior(i)), f"{stem}: an interior rainfall weight is not 1")
        _require(all(x == NODATA for i, x in enumerate(v) if not _interior(i)), f"{stem}: a ring value is not -9999")
    elif rule == "all_zero":
        _require(all(x == 0.0 for x in v), f"{stem}: not 0 on every cell")
    elif rule == "positive_inactive":
        _require(all(x > 0.0 for x in v), f"{stem}: a conductivity is not positive")
    else:
        raise PrepareError(f"internal error: rule {rule!r}")
    inner = [x for i, x in enumerate(v) if _interior(i)]
    return {"rule": rule, "min": min(v), "max": max(v), "interior_min": min(inner), "interior_max": max(inner),
            "n_interior": sum(map(_interior, range(len(v)))), "n_ring": sum(not _interior(i) for i in range(len(v))),
            "unique_values": sorted(set(v)) if len(set(v)) <= 4 else None}


def convert_map(source: Path, stem: str) -> tuple[bytes, dict, dict]:
    """Parse and check one IDRISI pair, then build (do not write) its ESRI ASCII bytes with verbatim tokens."""
    doc_raw, doc_src = _raw(source, stem + ".doc")
    img_raw, img_src = _raw(source, stem + ".img")
    doc = parse_doc(stem + ".doc", doc_raw)
    tokens = parse_img(stem + ".img", img_raw)
    values = [float(t) for t in tokens]
    for key, actual in (("min. value", min(values)), ("max. value", max(values))):
        _require(_declared_matches(doc["fields"][key], actual),
                 f"{stem}: DOC {key} {doc['fields'][key]} disagrees with the data ({actual})")
    name, xml_key, rule = MAPS[stem]
    data = esri_bytes(tokens)
    _require(esri_tokens(name, data) == tokens, f"{name}: written tokens differ from the .img tokens")
    record = {"file": name, "xml_key": xml_key, "active_in_v123": stem != "infil",
              "origin": f"converted IDRISI ASCII {stem}.doc + {stem}.img -> ESRI ASCII; every .img value token verbatim "
                        "in north-first row-major order (22 records x 11 tokens); no smoothing, rotation, filling, "
                        "resampling or reprinting; header: translated local frame (see grid)",
              "source": {"doc": doc_src, "img": img_src}, "doc_title": doc["fields"].get("file title"),
              "doc_lineage": doc["lineage"], "tokens_verbatim": True, "values": check_values(stem, rule, tokens)}
    return data, record, doc


def constant_map(token: str) -> bytes:
    return esri_bytes([token] * (NROWS * NCOLS))


# ----------------------------------------------------------------------------- forcing / composition / standardization
def remo_rainfall(source: Path) -> tuple[bytes, dict]:
    """CRLF -> LF and trailing whitespace only (accepted native-format normalizer), then the audited event: start
    16:13:43.00, thirty 60 s intervals of positive interval-ending intensity, one 1200 s zero recession ending
    17:03:43.00, total 3000 s."""
    raw, src = _raw(source, RAIN)
    data, rec = PC.normalize_rain(RAIN, raw)
    lf = P1.lf_normalize(RAIN, raw).decode("ascii")
    _require([ln.rstrip() for ln in lf.split("\n") if ln.strip()] == data.decode("ascii").rstrip("\n").split("\n"),
             f"{RAIN}: normalization changed more than trailing whitespace / the final newline")
    start, records = PC.native_rain_records(data)
    times = [start] + [t for t, _ in records]
    durations = [b - a for a, b in zip(times, times[1:])]
    _require(start == _secs(RAIN_START) and times[-1] == _secs(RAIN_END), f"{RAIN}: event is not {RAIN_START}..{RAIN_END}")
    _require(len(records) == 31 and durations[:30] == [60.0] * 30 and durations[30] == 1200.0,
             f"{RAIN}: intervals are not 30 x 60 s + one 1200 s recession")
    _require(all(r > 0.0 for _, r in records[:30]) and records[30][1] == 0.0, f"{RAIN}: intensity pattern changed")
    _require(times[-1] - start == STORMLENGTH_S, f"{RAIN}: record span is not {STORMLENGTH_S} s")
    rec.update(file=RAIN, xml_key="rainfall_data", sha256=sha(data), source=src,
               origin="upstream, CRLF->LF, trailing blank of the start record removed, final newline added "
                      "(PC.normalize_rain; every time and intensity token unchanged)",
               interpretation="native Set_rain_xml: record (t_k, i_k) is the intensity in mm/h over (t_{k-1}, t_k]; "
                              "the first record is the start time", start_s_of_day=start,
               intervals_s=durations, intensities_mm_h=[r for _, r in records])
    return data, rec


def grain_composition(tokens) -> dict:
    """The EXPLICIT benchmark assumption: six uniform fractions, phi_1 (finest) .. phi_6, each in [0, 1], closed."""
    _require(tokens is not None and len(tokens) == 6,
             "--grain-fractions requires exactly six values phi_1..phi_6 (an explicit benchmark assumption)")
    values = []
    for t in tokens:
        _require(isinstance(t, str) and _FRACTION.match(t.strip()) is not None,
                 f"grain fraction {t!r} is not a plain non-negative number")
        v = float(t)
        _require(math.isfinite(v) and 0.0 <= v <= 1.0, f"grain fraction {t!r} outside [0, 1]")
        values.append(v)
    total = math.fsum(values)
    _require(abs(total - 1.0) <= FRACTION_CLOSURE_TOL,
             f"grain fractions sum to {total!r}, not 1 within {FRACTION_CLOSURE_TOL}; nothing is renormalized")
    return {"given_tokens": [t.strip() for t in tokens], "values": values, "written_tokens": [repr(v) for v in values],
            "sum_fsum": total, "closure_tolerance": FRACTION_CLOSURE_TOL,
            "status": "EXPLICIT BENCHMARK ASSUMPTION supplied on the command line; NOT an original-study grain "
                      "measurement and NOT a verified ncf_input.dat decoding",
            "maps": "six uniform ESRI maps (same header as the DEM), read by BOTH MAHLERAN and SYRUP"}


def plot1_theta_sat(old_upstream: Path, old_manifest: Path) -> tuple[str, dict]:
    """Plot1's thetasat39.asc (previously pinned archive) holds ONE token on every cell; that token is the standardized
    theta_sat of every REMO cell (REMO's DAT rows 17/18 are not interpreted)."""
    PC.verify_upstream(old_upstream, old_manifest, THETA_SOURCE_CASE)
    original = (old_upstream / THETA_SOURCE_CASE / THETA_SOURCE).read_bytes()
    lf = P1.lf_normalize(THETA_SOURCE, original)
    _header, nrows, ncols, _rows = P1.read_ascii_grid(THETA_SOURCE, lf)
    toks = [t for ln in lf.decode("ascii").split("\n")[6:6 + nrows] for t in ln.split()]
    _require(len(toks) == nrows * ncols and len(set(toks)) == 1, f"{THETA_SOURCE} is not one uniform token")
    _require(0.0 < float(toks[0]) <= 1.0, f"{THETA_SOURCE} value outside (0, 1]")
    return toks[0], {"repository": PC.UPSTREAM_REPOSITORY, "commit": P1.UPSTREAM_COMMIT,
                     "manifest_sha256": P1.MANIFEST_SHA256, "path": f"{THETA_SOURCE_CASE}/{THETA_SOURCE}",
                     "sha256": sha(original), "uniform_token": toks[0], "grid": [nrows, ncols]}


def _row_tokens(line: str) -> list[str]:
    return [t for t in re.split(r"[\s,]+", line.strip()) if t]


def audit_remo_dat(source: Path, old_upstream: Path, old_manifest: Path) -> dict:
    """Inventory only. Anchors used: the seven file-name rows, row 24 (3000) and row 32/33 token counts. The structural
    alignment with the commented v1.01.4 Abbott DAT (previously pinned archive) is EVIDENCE for row 32 being a
    six-class composition row, not a verified decoding: no reader of this pre-1.01.4 format exists."""
    raw, src = _raw(source, DAT)
    lines = P1.lf_normalize(DAT, raw).decode("ascii").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    _require(len(lines) == 39, f"{DAT}: {len(lines)} rows, the audited file has 39")
    _require(tuple(ln.strip() for ln in lines[:7]) == DAT_NAME_LINES, f"{DAT}: file-name rows changed")
    _require(_row_tokens(lines[23]) == ["3000"], f"{DAT}: row 24 is not 3000")
    row32, row33 = _row_tokens(lines[31]), _row_tokens(lines[32])
    _require(len(row32) == 6 and len(row33) == 6, f"{DAT}: rows 32/33 do not hold six values")
    candidate = [P1._num(t) for t in row32]
    PC.verify_upstream(old_upstream, old_manifest, ABBOTT_CASE)
    ab_ncf = P1.lf_normalize(ABBOTT_NCF, (old_upstream / ABBOTT_CASE / ABBOTT_NCF).read_bytes()).decode("latin-1").split("\n")
    ab_dat = P1.lf_normalize(ABBOTT_DAT, (old_upstream / ABBOTT_CASE / ABBOTT_DAT).read_bytes()).decode("latin-1").split("\n")
    _require(ab_dat[0].strip() == "Parameter specification for Mahleran Version 1.01.4", "Abbott DAT header changed")
    # Anchors of the Abbott pair: ncf row r <-> DAT line r + 3 (three header/folder lines).
    _require(ab_ncf[30].split()[0] == "152.0d-6" and ab_dat[33].startswith("152.0d-6 #hz"), "Abbott hz anchor moved")
    _require([ab_ncf[r].strip() for r in range(31, 37)] == [ab_dat[r + 3].strip() for r in range(31, 37)]
             == [f"ab_phi{k}" for k in range(1, 7)], "Abbott phi-map anchor moved")
    _require("ps_init_sd" in ab_dat[40], "Abbott ps_init_sd anchor moved")

    def comment(line: str) -> str:
        return line.split("#", 1)[1].strip() if "#" in line else ""

    alignment = []
    for n, line in enumerate(lines, start=1):
        rows = [n] if n <= 31 else (list(range(32, 38)) if n == 32 else [n + 5])
        ab = [ab_ncf[r - 1] for r in rows if r - 1 < len(ab_ncf)]
        alignment.append({"remo_row": n, "remo": line.strip(), "remo_n_tokens": len(_row_tokens(line)),
                          "abbott_ncf_rows": rows, "abbott_ncf": [a.strip() for a in ab],
                          "abbott_ncf_n_tokens": [len(_row_tokens(a)) for a in ab],
                          "abbott_v1014_comment": [comment(ab_dat[r + 2]) for r in rows if r + 2 < len(ab_dat)]})
    return {"status": "inventory only; no pre-1.01.4 reader exists; NO numeric row is interpreted or migrated and no "
                      "calibration equivalence is claimed",
            "source": src, "file_name_rows": {str(i + 1): lines[i].strip() for i in range(7)},
            "file_name_resolution": {"topo": "topo.doc/.img (dem)", "veget": "veget.doc/.img (vegetation; row 7 cover)",
                                     RAIN: RAIN, "infil": "infil.doc/.img (ksat map; inactive here)",
                                     "arm": "arm.doc/.img (rainfall mask)", "pave": "pave.doc/.img (pavement)"},
            "row_24_stormlength_candidate_s": 3000.0,
            "row_32_composition_candidate": {"tokens": row32, "values": candidate, "sum": math.fsum(candidate),
                                             "next_row_33": row33,
                                             "status": "CANDIDATE ONLY (structural evidence, not a verified decoding)"},
            "structural_evidence": ("REMO rows 1-31 align row-for-row with the Abbott ncf_input V1_01 rows whose "
                                    "commented v1.01.4 DAT gives model/infiltration/friction/storm/density/hz meanings; "
                                    "REMO row 32 (six numbers) sits where Abbott holds the six phi map names, and REMO "
                                    "rows 33-39 then align with Abbott ps_init_sd (6), Cs (3), alpha (3), spa, spb, spc, "
                                    "hs (6 each) by token count. REMO rows 17/18 are numeric where Abbott names "
                                    "moisture maps, so the formats are not identical."),
            "unrepresented_rows": {str(n): lines[n - 1].strip() for n in range(8, 40) if n not in (24,)},
            "alignment_with_abbott_v1014": alignment}


# ----------------------------------------------------------------------------- XML
def xml_edits() -> list[tuple[str, str, str]]:
    edits = [("input_folder", '<input_folder value=".\\Input\\input_p1\\" />', f'<input_folder value="./Input/{CASE}/" />'),
             ("output_folder", '<output_folder value=".\\Output\\" />', '<output_folder value="./Output/" />'),
             ("finalInfiltrationRateDistribution", '<finalInfiltrationRateDistribution value="normal" />',
              '<finalInfiltrationRateDistribution value="deterministic" />')]
    for tag, old, new in (("dem", "p1dem.asc", DEM), ("rainfall_data", "p1_01_08_06.dat", RAIN),
                          ("rainfall-scaling_map", "rm_new.asc", RM), ("vegetation-cover_map", "p1vegcover.asc", VEG),
                          ("pavement_map", "p1pavcoverveg.asc", PAVE), ("surface-type_map", "p1_surface_type.asc", STYPE),
                          ("final_infiltration_map", "p1ksat290806.asc", KSAT_REF),
                          ("initial_soil-moisture_map", "p1sm290905.asc", ""),
                          ("saturated_soil-moisture_map", "thetasat39.asc", THETA)):
        edits.append((tag, f'<{tag} value="{old}" />', f'<{tag} value="{new}" />'))
    edits.append(("stormlength", '<stormlength value="5400.0" />', f'<stormlength value="{STORMLENGTH_TOKEN}" />'))
    edits += [(f"particle_size_map/phi_{k}", f"<phi_{k}>plot1_phi1.asc</phi_{k}>", f"<phi_{k}>{PHI[k - 1]}</phi_{k}>")
              for k in range(1, 7)]
    return edits


def effective_xml(root_xml: bytes) -> tuple[bytes, list[dict]]:
    _require(sha(root_xml) == P1.ROOT_XML_SHA256, "reference root mahleran_input.xml differs from the audited pin")
    text, applied = root_xml.decode("utf-8"), []
    for label, old, new in xml_edits():
        _require(text.count(old) == 1, f"expected exactly one {old!r} in the root XML")
        text = text.replace(old, new)
        applied.append({"element": label, "from": old, "to": new})
    out = text.encode("utf-8")
    before, after = P1._flatten(root_xml), P1._flatten(out)
    _require(set(before) == set(after), "XML element structure changed")
    changed = sorted(k for k in before if before[k] != after[k])
    expected = sorted("/" + e["element"].replace("/", "#1/") + "#1" for e in applied)
    _require(changed == expected, f"XML edits touched {changed}, expected only {expected}")
    tree = ET.fromstring(out)
    fixed = {**P1.FIXED_SETTINGS, "stormlength": STORMLENGTH_TOKEN, "friction_factor_type": "1",
             "use_final_infiltration_map": "false", "use_initial_soil_moisture_map": "false",
             "use_saturated_soil_moisture_map": "true", "use_suction_map": "false", "use_drainage_map": "false",
             "use_friction_factor_map": "false", "number_of_surface_types": "1", "flow_direction": "4",
             "initial_soil-moisture_map": ""}
    for tag, value in fixed.items():
        _require(tree.find(tag) is not None and tree.find(tag).get("value") == value,
                 f"{tag} is not {value!r}; the audited standardized configuration changed")
    return out, applied


# ----------------------------------------------------------------------------- driver
def plan(grain_tokens, source: Path = DEFAULT_SOURCE, manifest: Path = DEFAULT_MANIFEST,
         reference: Path = P1.DEFAULT_REFERENCE, old_upstream: Path = P1.DEFAULT_UPSTREAM,
         old_manifest: Path = P1.DEFAULT_MANIFEST) -> dict:
    """Every check and every derived byte; writes nothing."""
    source, reference, old_upstream = Path(source).resolve(), Path(reference).resolve(), Path(old_upstream).resolve()
    composition = grain_composition(grain_tokens)
    verify_snapshot(source, manifest)
    xml, edits = effective_xml((reference / "mahleran_input.xml").read_bytes())
    files, records = {}, []

    def add(fname: str, data: bytes, rec: dict) -> None:
        _require(fname not in files, f"{fname} written twice")
        files[fname] = data
        records.append({**rec, "file": fname, "sha256": sha(data)})

    geometries = {}
    for stem in MAPS:
        data, rec, doc = convert_map(source, stem)
        geometries[stem] = doc_geometry(stem + ".doc", doc)
        add(MAPS[stem][0], data, rec)
    first = geometries["topo"]
    _require(all(g == first for g in geometries.values()), f"DOC geometries disagree: {geometries}")
    theta_token, theta_src = plot1_theta_sat(old_upstream, Path(old_manifest))
    add(THETA, constant_map(theta_token),
        {"xml_key": "saturated_soil-moisture_map", "active_in_v123": True, "source": theta_src,
         "origin": f"STANDARDIZED (derived): Plot1 {THETA_SOURCE}'s single token {theta_token} on every REMO cell"})
    add(STYPE, constant_map("1"), {"xml_key": "surface-type_map", "active_in_v123": True,
                                   "origin": "STANDARDIZED (derived): every cell surface type 1 (one type, Plot1 XML)"})
    for k, (fname, token) in enumerate(zip(PHI, composition["written_tokens"]), start=1):
        add(fname, constant_map(token), {"xml_key": f"phi_{k}", "active_in_v123": True,
                                         "origin": f"BENCHMARK ASSUMPTION (derived): uniform phi_{k} = {token} on every "
                                                   "cell from --grain-fractions"})
    rain, rain_rec = remo_rainfall(source)
    files[RAIN] = rain
    records.append(rain_rec)
    refs = P1.referenced_files(xml)
    _require(set(refs.values()) == set(files), f"XML references {sorted(set(refs.values()))} != staged {sorted(files)}")
    dat = audit_remo_dat(source, old_upstream, Path(old_manifest))
    composition["equals_dat_row32_candidate"] = composition["values"] == dat["row_32_composition_candidate"]["values"]
    grid = {"nrows": NROWS, "ncols": NCOLS, "cellsize_m": CELLSIZE, "n_interior": N_INTERIOR, "n_ring": N_RING,
            "doc": first, "written_header": list(ESRI_HEADER),
            "written_lower_left_corner_m": [0.0, 0.0],
            "translation_from_source_frame_m": [-first["implied_source_lower_left_corner_m"][0],
                                                -first["implied_source_lower_left_corner_m"][1]],
            "order": "IDRISI .img record 1 = north-west cell, row-major (north-first); written as ESRI rows 1..22 "
                     "(north-first) of 11 tokens; MAPLE's reader flips to row 0 = south",
            "same_files_for_both_models": True}
    return {"xml": xml, "edits": edits, "files": files, "records": records, "grid": grid, "composition": composition,
            "dat_audit": dat}


STANDARDIZED_ASSUMPTIONS = [
    "Plot1 root mahleran_input.xml (Laurap1, v1.2.3, sha pinned in prepare_p1) for EVERY coefficient: infiltration model "
    "and parameter type, deterministic final infiltration rate, wetting-front suction, drainage, initial moisture, soil "
    "thickness, constant type-1 friction factor, raindrop a/b/c/d/max, particle density, active_layer_sensitivity, KE "
    "model, D4 flow direction, routing method 5, sediment routing method, dt 1 s, event runtype, update_topography n",
    "theta_sat: Plot1 thetasat39.asc uniform token on every REMO cell (derived map)",
    "surface type: one type, derived all-1 map",
    "grain composition: uniform six-class fractions from --grain-fractions (benchmark assumption, both models)",
    "initial soil-moisture map: none (XML reference emptied; inactive in the Plot1 configuration)",
    "final infiltration map: converted REMO infil referenced only; inactive (Plot1 parameter type, not DAT inf_type 4)",
    "stormlength 3000 s = rain record span = DAT row 24 token: a common window, not a flow-complete claim",
    "horizontal frame: translated local origin (0, 0) at the lower-left cell corner; 0.5 m cells kept",
    "MAPLE bed (recipe): Plot1 recipe voxel/active-layer/bulk-density/fill/headroom assumptions",
]


def prepare(output: Path, grain_tokens, build_name: str = P1.DEFAULT_LEDGER_BUILD, source: Path = DEFAULT_SOURCE,
            manifest: Path = DEFAULT_MANIFEST, reference: Path = P1.DEFAULT_REFERENCE,
            old_upstream: Path = P1.DEFAULT_UPSTREAM, old_manifest: Path = P1.DEFAULT_MANIFEST) -> dict:
    output, source, reference = Path(output).resolve(), Path(source).resolve(), Path(reference).resolve()
    manifest = Path(manifest).resolve()
    pin, info, source_root = P1.verify_current_build(build_name)  # historical/uncorrected builds refused before writing
    forbidden = [reference, source, manifest.parent, Path(old_upstream), *P1.CASE_TREES, pin["build"],
                 source_root]
    _require(not output.exists(), f"output {output} exists; a NEW directory is required")
    _require(not any(output.is_relative_to(r.resolve()) or r.resolve().is_relative_to(output) for r in forbidden),
             "output overlaps a reference, snapshot, input, case or build tree")
    reference_before = P1.inventory(reference)
    p = plan(grain_tokens, source, manifest, reference, old_upstream, old_manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        shutil.copytree(source_root / "src", stage / "src")
        shutil.copytree(source_root / "nbproject", stage / "nbproject")
        shutil.copy2(source_root / "Makefile", stage / "Makefile")
        bad = [n for n, h in info["source_sha256"].items() if P1.sha(stage / n) != h]
        _require(not bad, f"copied sources differ from the build receipt: {bad[:5]}")
        (stage / "mahleran_input.xml").write_bytes(p["xml"])
        (stage / "Input" / CASE).mkdir(parents=True)
        for fname, data in p["files"].items():
            with (stage / "Input" / CASE / fname).open("xb") as handle:
                handle.write(data)
        (stage / "Output").mkdir()
        _require(P1.inventory(reference) == reference_before, "reference tree changed during preparation")
        report = {
            "schema": MANIFEST_SCHEMA,
            "status": "prepared, no storm executed; independent review pending",
            "case": f"MAHLERAN_inputs/{CASE} {QUALIFICATION}", "qualification_scope": QUALIFICATION,
            "reference_root": str(reference), "copy_root": str(output),
            "original_sha256": reference_before, "prepared_sha256": P1.inventory(stage),
            "case_input_sha256": {f"Input/{CASE}/{n}": P1.sha(stage / "Input" / CASE / n) for n in sorted(p["files"])},
            "upstream": {"repository": PC.UPSTREAM_REPOSITORY, "commit": UPSTREAM_COMMIT, "tree": UPSTREAM_TREE,
                         "case": CASE, "snapshot_source": str(source), "manifest": str(manifest),
                         "manifest_sha256": MANIFEST_SHA256, "file_count": SNAPSHOT_FILE_COUNT,
                         "expanded_bytes": SNAPSHOT_EXPANDED_BYTES, "archive_sha256": SNAPSHOT_ARCHIVE_SHA256,
                         "remo_file_count": REMO_FILE_COUNT, "raw_inputs_used": sorted(RAW_INPUTS)},
            "standardization_sources": {"old_upstream": str(Path(old_upstream).resolve()),
                                        "old_manifest": str(Path(old_manifest).resolve()),
                                        "old_manifest_sha256": P1.MANIFEST_SHA256, "old_commit": P1.UPSTREAM_COMMIT},
            "root_xml_sha256": P1.ROOT_XML_SHA256, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
            "inputs": p["records"], "grid": p["grid"], "grain_composition": p["composition"],
            "parameters": {"build": build_name, "grain_fractions": p["composition"]["given_tokens"],
                           "stormlength_s": STORMLENGTH_S, "time_step_s": 1.0},
            "standardized_assumptions": STANDARDIZED_ASSUMPTIONS,
            "build": P1.current_build_record(build_name, pin, info, source_root,
                                             source_change="inherited: dry-cell raindrop detachment/splash disabled; "
                                                           "wet branch unchanged; local rain index corrected "
                                                           "(infilt.for:71)"),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (supplied veget map, verified all 0)",
                                 "pavement": "supplied pave map (verified all 0)",
                                 "direct_dry_splash": "disabled (inherited build)", "rain_assisted_wet_detachment": "enabled",
                                 "window": "stormlength 3000 s (rain span; not a flow-complete claim)"},
            "preparer": {"prepare_remo.py": P1.sha(Path(__file__).resolve()), "prepare_p1.py": P1.sha(Path(P1.__file__)),
                         "prepare_companion.py": P1.sha(Path(PC.__file__))},
            "dat_audit": p["dat_audit"],
            "limits": ["run_mahleran.py inventories Input/input_p1 only; run prepare_remo.py --check before and after",
                       "REMO ncf_input.dat calibration unrepresented; grain composition is an explicit assumption",
                       "legacy replay in SYRUP is unlimited-supply fixed-composition, not finite-bed qualification",
                       "3000 s ends with the rain record; outflow recession beyond it is not simulated"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        _require(not output.exists(), f"output {output} appeared during preparation; refusing to replace it")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


TOP_LEVEL = {"src", "nbproject", "Makefile", "mahleran_input.xml", "Input", "Output", "benchmark_manifest.json"}


def check_prepared(prepared: Path) -> dict:
    """Strict re-verification (own check: other companion checks pin their old cases): runner inventories, the whole
    Input file set, the effective XML, the corrected build and its 95 copied sources, AND a fresh re-derivation from the
    pinned raw snapshot with the recorded parameters that must reproduce every staged byte and input record."""
    prepared = Path(prepared).resolve()
    m = json.loads((prepared / "benchmark_manifest.json").read_text())
    _require(m.get("schema") == MANIFEST_SCHEMA and m["upstream"]["case"] == CASE, "prepared tree is not a REMO companion")
    _require({p.name for p in prepared.iterdir()} == TOP_LEVEL, "prepared tree top-level entries changed")
    _require(P1.inventory(prepared) == m["prepared_sha256"], "prepared tree inventory changed")
    _require(P1.inventory(Path(m["reference_root"])) == m["original_sha256"], "reference tree changed")
    present = {p.relative_to(prepared).as_posix() for p in (prepared / "Input").rglob("*") if p.is_file()}
    _require(present == set(m["case_input_sha256"]), "case input file set changed")
    _require(all(P1.sha(prepared / n) == h for n, h in m["case_input_sha256"].items()), "case input bytes changed")
    _require(sha(prepared / "mahleran_input.xml") == m["effective_xml_sha256"], "effective XML changed")
    name = m["build"]["name"]
    pin, info, source_root = P1.verify_current_build(name)
    for key, want in (("executable_sha256", pin["executable_sha256"]), ("build_json_sha256", pin["build_json_sha256"]),
                      ("dir", str(pin["build"])), ("infilt_for_sha256", P1.CORRECTED_INFILT_SHA256),
                      ("n_sources", len(info["source_sha256"]))):
        _require(m["build"].get(key) == want, f"build {key} differs from the corrected pin")
    bad = [n for n, h in info["source_sha256"].items() if P1.sha(prepared / n) != h]
    _require(not bad, f"prepared build sources differ: {bad[:5]}")
    std = m["standardization_sources"]
    p = plan(m["grain_composition"]["given_tokens"], Path(m["upstream"]["snapshot_source"]), Path(m["upstream"]["manifest"]),
             Path(m["reference_root"]), Path(std["old_upstream"]), Path(std["old_manifest"]))
    _require(p["xml"] == (prepared / "mahleran_input.xml").read_bytes(), "effective XML does not re-derive")
    _require(all((prepared / "Input" / CASE / n).read_bytes() == d for n, d in p["files"].items())
             and {f"Input/{CASE}/{n}" for n in p["files"]} == present, "staged inputs do not re-derive from the snapshot")
    _require(json.loads(json.dumps(p["records"])) == m["inputs"], "input records do not re-derive")
    preparer_now = {"prepare_remo.py": P1.sha(Path(__file__).resolve()), "prepare_p1.py": P1.sha(Path(P1.__file__)),
                    "prepare_companion.py": P1.sha(Path(PC.__file__))}
    return {"case": CASE, "status": "verified", "effective_xml_sha256": m["effective_xml_sha256"], "build": name,
            "n_build_sources_verified": len(info["source_sha256"]), "rederived_from_snapshot": True,
            "preparer_unchanged_since_preparation": preparer_now == m["preparer"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, help="NEW prepared MAHLERAN tree")
    ap.add_argument("--grain-fractions", nargs=6, metavar="PHI", default=None,
                    help="REQUIRED for preparation/audit: six uniform fractions phi_1..phi_6 (sum 1); an explicit "
                         "benchmark assumption, not a measurement")
    ap.add_argument("--build", choices=sorted(P1.BUILDS), default=P1.DEFAULT_LEDGER_BUILD,
                    help=f"corrected build for the NEW tree (admitted: {sorted(P1.CURRENT_BUILDS)}; historical names "
                         "are recognized only to be refused before anything is written)")
    ap.add_argument("--snapshot-source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--snapshot-manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--reference", type=Path, default=P1.DEFAULT_REFERENCE)
    ap.add_argument("--audit-only", action="store_true", help="verify and print the audit; write nothing")
    ap.add_argument("--check", type=Path, help="re-verify an existing prepared REMO companion; write nothing")
    args = ap.parse_args(argv)
    try:
        if args.check:
            _require(args.grain_fractions is None and args.output is None,
                     "--check takes no --grain-fractions/--output (the recorded parameters are re-verified)")
            out = check_prepared(args.check)
        elif args.audit_only:
            p = plan(args.grain_fractions, args.snapshot_source, args.snapshot_manifest, args.reference)
            out = {"qualification_scope": QUALIFICATION, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
                   "inputs": p["records"], "grid": p["grid"], "grain_composition": p["composition"],
                   "dat_audit": p["dat_audit"]}
        else:
            _require(args.output is not None, "--output is required")
            r = prepare(args.output, args.grain_fractions, args.build, args.snapshot_source, args.snapshot_manifest,
                        args.reference)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build", "grain_composition")}
    except PrepareError as exc:
        print(f"prepare_remo refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
