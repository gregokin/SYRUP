"""Prepare, but do not run, the STANDARDIZED modern-XML matched companion of upstream MAHLERAN_inputs
"Shrubland Big Plot" (pinned snapshot ddb77c22945357c7978b6d9710c1676cbd2159bc, the same snapshot as REMO) for the existing
benchmarks/phase7/run_mahleran.py and the existing masked MAPLE-SYRUP importer (cases/shrubland_companion/recipe.yaml).

USER-SELECTED scenario (2026-11-06, agent_handoffs/tasks/mahleran_new_cases_20261106/shrubland_user_selection.json): "Run
this standardized comparison". It uses:
  * the supplied NATIVE 1 m terrain shrubland_bigplot_1_0m.asc (35 x 18 file grid, native computed interior 33 x 16 = 528
    cells; NOT the cutsinks variant, which changes valid heights), every token verbatim (CRLF -> LF only);
  * one SHARED rainfall mask: the supplied 1 m rainmask (506 rain-active interior cells) with EXACTLY the two rain-active
    interior cells that have no pavement value, north-first 1-based (31, 2) and (33, 4), made inactive (-9999), giving
    504 active / 24 inactive interior cells = 504 m2. The full 18 x 35 field (630 m2) is NOT the computed area;
  * pavement from the supplied 1 m map: the legitimate NoData marker -999 -> -9999 (the DEM's), active values unchanged,
    every inactive interior cell -9999 (all exact changes recorded);
  * a declared RECTANGULAR storm: constant 97 mm/h for 1200 s (the E2 mean intensity and duration reported by Scoging,
    Parsons & Abrahams 1992; NOT an observed hyetograph), then zero rain to the 3000 s common window (1200 s rain +
    1800 s recession, an explicit benchmark duration, not a flow-complete claim);
  * a uniform six-class composition from the supplied `grain_size data.xls`: the mean over its 3 samples of the
    incremental fractions of the cumulative-percentage rows (transcribed below with the spreadsheet's own stored `ave`
    column, which must agree with the recomputation); no spatial grain map exists;
  * vegetation all 0 (as Wise), surface type all 1, Plot1's uniform theta_sat token, and the audited Plot1 (Laurap1,
    v1.2.3) hydrology / friction / sediment coefficients exactly as REMO (raw ksat / ksat_cor maps: units uncertain, NOT
    adopted; the XML final-infiltration and initial-moisture references are emptied, both inactive).
No field calibration, observed-hydrograph reproduction or original model configuration exists or is claimed:
shrubland_bigplot_0_5m.dat is an XYZ topographic survey and is never decoded as a configuration. Archived executables
and results are hashed for snapshot membership only, never parsed or executed. Fixed elevation and routing
(update_topography n, method 5), dt 1 s, event runtype, no direct dry splash (inherited corrected build), rain-assisted
wet detachment retained; the native v1.2.3 pavement rescaling of the grain fractions applies in both models.

Every staged property map carries the DEM's six header records verbatim (all headers aligned); the raw DEM with its
NoData stays the hydraulic/source authority (masked missing-terrain policy, the Wise pattern); no padding, extrapolation,
smoothing, rotation, filling or sink carving.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_companion as PC  # noqa: E402  (accepted: native rainfall format, repository constant)
import prepare_p1 as P1  # noqa: E402  (accepted: pins, corrected builds, LF, XML flatten, inventory)
import prepare_remo as R  # noqa: E402  (accepted: snapshot constants, git blob hash, Plot1 theta_sat; grid-independent only)
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

GROUP = "Shrubland Big Plot"
CASE = "Shrubland_Big_Plot"  # staged input folder (no spaces); the raw group folder name is GROUP
MANIFEST_SCHEMA = "syrup.shrubland_companion_manifest.v1"
# sha256(source_manifest.json) of the snapshot, independently rehashed by Root (same digest as prepare_remo's pin).
MANIFEST_SHA256 = "267ea48c4512b9b6e3bc568a5c605a057f83167cced3c08924ebcfc1645cb720"
GROUP_FILE_COUNT = 28
DEM_RAW, RAIN_RAW, PAVE_RAW, VEG_RAW = ("shrubland_bigplot_1_0m.asc", "shrubland_bigplot_1_0m_rainmask.asc",
                                        "shrubland_bigplot_1_0m_pavement.asc", "shrubland_bigplot_1_0m_vegetation.asc")
CUTSINKS_RAW, GRAIN_XLS = "shrubland_bigplot_1_0m_cutsinks.asc", "grain_size data.xls"
NOT_ADOPTED = {"shrubland_bigplot_1_0m_ksat.asc": "raw ksat map: units uncertain; NOT adopted (Plot1 infiltration)",
               "shrubland_bigplot_1_0m_ksat_cor.asc": "corrected ksat map: units uncertain; NOT adopted",
               CUTSINKS_RAW: "sink-cut DEM: changes valid heights; NOT selected",
               "shrubland_bigplot_0_5m.dat": "XYZ topographic survey; NOT a model configuration or rainfall; never decoded",
               "makeasc.exe": "archived executable: hashed for membership only, never executed"}
# Every raw file used (bytes, sha256, git blob SHA-1), transcribed from the snapshot manifest and enforced against it.
RAW_INPUTS = {
    DEM_RAW: (5125, "ee612980d1f8487d10b52acc4c01262bafdff0c48b6a5654b9747fb53de38a51",
              "e69e0e8ec9b2f7d922519258e5afa861bb9d2844"),
    RAIN_RAW: (1592, "6a8920e16fa93d83bc7e5740837575d2622f8813dcf959f47eccdf65232d4921",
               "71267df30772581f50391f042f7153ec7b36255f"),
    PAVE_RAW: (6575, "792d868e86f5e754ee9c78d1178365a174dcd726d6c68810b73cea478f5f2b4c",
               "7ac84be109f9ad07bcddfc056d154595e5aea2ad"),
    VEG_RAW: (6570, "fe4e78066c39557d9a444ed42420fc358a136354b1c4a1fe3c7685ea4e3d2e37",
              "8e893b8974eb7a19f889c45f02b562602d80f7c5"),
    CUTSINKS_RAW: (5888, "48698b71b401c1e0042ca88332034c3e414b3a7d70253707fe4f2dba5fea3580",
                   "0191a3de2753c40b23c49d7dd2e5d0f32691c857"),
    GRAIN_XLS: (14336, "8832b2d37f63c4708d40284de27c300e1cbc0a06c6fb21c58f1ee9e5426cb7a6",
                "16e551f5d91ef2bfa0a7c861ce3d8d8883b38e41"),
}

NROWS, NCOLS, CELLSIZE = 35, 18, 1.0
N_INTERIOR = (NROWS - 2) * (NCOLS - 2)
MARKER, PAVE_MARKER = "-9999", -999.0
EXCLUDED_NORTH_FIRST_1BASED = ((31, 2), (33, 4))
EXPECTED = {"rain_active_interior": 506, "n_active": 504, "n_inactive_interior": 24, "dem_valid": 598}
STORMLENGTH_S, STORMLENGTH_TOKEN = 3000.0, "3000.0"
RAIN_MM_H, RAIN_DURATION_S = 97.0, 1200.0
RAIN_FILE = "shrubland_e2_97mmh_1200s.dat"
RAIN_BYTES = b"00:00:00.00\n00:20:00.00 97.0\n00:50:00.00 0.0\n"
DEM, RM, PAVE = DEM_RAW, "shrubland_rainmask_shared.asc", "shrubland_pavement_masked.asc"
VEG, STYPE, THETA = "shrubland_vegetation_zero.asc", "shrubland_surface_type_1.asc", "shrubland_thetasat_plot1_const.asc"
PHI = tuple(f"shrubland_phi{k}_const.asc" for k in range(1, 7))
FORCING_SOURCE = {"citation": "Scoging, H.M., Parsons, A.J. and Abrahams, A.D. (1992) Application of a dynamic overland-flow "
                              "hydraulic model to a semi-arid hillslope, Walnut Gulch, Arizona. In: Overland Flow: "
                              "Hydraulics and Erosion Mechanics",
                  "reported": {"E2_average_rainfall_mm_per_h": 97, "E2_duration_min": 20},
                  "evidence": "agent_handoffs/tasks/mahleran_new_cases_20261106/shrubland_forcing_evidence.json",
                  "selection": "agent_handoffs/tasks/mahleran_new_cases_20261106/shrubland_user_selection.json",
                  "status": "declared rectangular approximation of the reported mean; NOT an observed hyetograph"}
# Transcription of `grain_size data.xls` Sheet1 (Root extraction, task-local pinned xlrd 2.0.2; never parsed here):
# cumulative percentage passing per sample at each upper limit, and the sheet's stored `ave` column (fraction).
GRAIN_LIMITS_MM = ("<0.0625", "<0.25", "<0.5", "<2", "<12", ">12 (final row, 100)")
GRAIN_CUMULATIVE_PERCENT = {"sample 1": (17.0, 35.0, 41.0, 49.0, 88.0, 100.0),
                            "sample 2": (12.0, 52.0, 73.0, 92.0, 100.0, 100.0),
                            "sample 3": (12.0, 51.0, 76.0, 95.0, 100.0, 100.0)}
GRAIN_SHEET_AVE = (0.13666666666666666, 0.32333333333333336, 0.1733333333333333, 0.15333333333333335,
                   0.1733333333333333, 0.04)
QUALIFICATION = ("standardized modern-XML matched companion (USER-SELECTED): native 1 m Shrubland Big Plot terrain, shared "
                 "rain mask excluding the 2 rain-active cells without pavement, supplied pavement, declared rectangular "
                 "97 mm/h x 1200 s storm in a 3000 s window, uniform grain composition from grain_size data.xls, zero "
                 "vegetation, Plot1 hydrology/friction/sediment coefficients; NOT an observed-hyetograph, field-calibration "
                 "or original-configuration reproduction")
STANDARDIZED_ASSUMPTIONS = [
    "Plot1 root mahleran_input.xml coefficients (as REMO): infiltration model/type, deterministic final infiltration, "
    "suction, drainage, initial moisture, soil thickness, constant type-1 friction, raindrop a/b/c/d/max, density, "
    "active_layer_sensitivity, KE model, D4, routing method 5, sediment routing, dt 1 s, event runtype, update_topography n",
    "rainfall: constant 97 mm/h over (0, 1200] s, 0 over (1200, 3000] s (declared rectangle; user-selected)",
    "window: 3000 s common benchmark duration (not flow-complete)",
    "theta_sat: Plot1 thetasat39.asc uniform token on every active and ring cell; -9999 on inactive interior",
    "grain composition: uniform mean of the 3 grain_size data.xls samples; -9999 on inactive interior; native pavement "
    "rescaling applies in both models",
    "vegetation: all 0 (supplied 1 m vegetation map replaced); surface type: all 1",
    "raw ksat / ksat_cor maps NOT adopted; final-infiltration and initial-moisture XML references emptied (inactive)",
    "shared mask: the 2 rain-active cells without pavement are inactive (rmask -9999, native export receivers)",
    "MAPLE bed (recipe): Plot1 recipe bed assumptions; masked missing-terrain policy bed-only placeholders (Wise)",
]


# ----------------------------------------------------------------------------- snapshot identity
def verify_snapshot(source: Path, manifest_path: Path) -> dict:
    """Bind the pinned snapshot manifest, then EVERY file of the Shrubland Big Plot group (membership, size, SHA-256, git
    blob SHA-1; no extra, missing or symlinked entry), then the pinned records of every raw file used."""
    raw = Path(manifest_path).read_bytes()
    _require(sha(raw) == MANIFEST_SHA256, f"snapshot manifest {manifest_path} hash differs from the pin")
    m = json.loads(raw)
    for key, want in (("repository", PC.UPSTREAM_REPOSITORY), ("commit", R.UPSTREAM_COMMIT), ("tree", R.UPSTREAM_TREE),
                      ("file_count", R.SNAPSHOT_FILE_COUNT), ("expanded_bytes", R.SNAPSHOT_EXPANDED_BYTES),
                      ("archive_sha256", R.SNAPSHOT_ARCHIVE_SHA256)):
        _require(m.get(key) == want, f"snapshot manifest {key} is {m.get(key)!r}, not the pinned {want!r}")
    _require(len(m["files"]) == R.SNAPSHOT_FILE_COUNT, "snapshot manifest file list is not the pinned 1728 files")
    folder = Path(source) / GROUP
    _require(folder.is_dir() and not folder.is_symlink(), f"snapshot folder {folder} missing or a symlink")
    listed = {k[len(GROUP) + 1:]: v for k, v in m["files"].items() if k.startswith(GROUP + "/")}
    _require(len(listed) == GROUP_FILE_COUNT, f"manifest lists {len(listed)} {GROUP} files, not {GROUP_FILE_COUNT}")
    entries = list(folder.rglob("*"))
    _require(not any(p.is_symlink() for p in entries), f"snapshot {GROUP} holds a symlink; refusing")
    present = {p.relative_to(folder).as_posix() for p in entries if p.is_file()}
    _require(present == set(listed), f"snapshot {GROUP} files differ from manifest: extra {sorted(present - set(listed))}, "
                                     f"missing {sorted(set(listed) - present)}")
    for name, rec in sorted(listed.items()):
        data = (folder / name).read_bytes()  # hashed only; nothing here is parsed or executed
        _require(len(data) == rec["bytes"] and sha(data) == rec["sha256"] and R._git_blob_sha1(data) == rec["git_blob_sha1"],
                 f"snapshot {GROUP}/{name} changed")
    for name, pin in RAW_INPUTS.items():
        rec = listed.get(name)
        _require(rec is not None and (rec["bytes"], rec["sha256"], rec["git_blob_sha1"]) == pin,
                 f"manifest record of {GROUP}/{name} differs from the pinned raw input")
    return listed


def _raw(source: Path, name: str) -> tuple[bytes, dict]:
    _require(name in RAW_INPUTS, f"{name} is not a pinned raw input")
    data = (Path(source) / GROUP / name).read_bytes()
    n, digest, blob = RAW_INPUTS[name]
    _require((len(data), sha(data), R._git_blob_sha1(data)) == (n, digest, blob), f"snapshot {GROUP}/{name} changed")
    return data, {"repository": PC.UPSTREAM_REPOSITORY, "commit": R.UPSTREAM_COMMIT, "path": f"{GROUP}/{name}",
                  "bytes": n, "sha256": digest, "git_blob_sha1": blob}


# ----------------------------------------------------------------------------- 35 x 18 rasters
def parse_grid(name: str, lf: bytes) -> tuple[list[str], dict, list[str]]:
    """(six header records verbatim, header values, body tokens in file order). Strict: native key order, 35 x 18 at 1 m,
    exactly 35 records of 18 plain numeric tokens, nothing but whitespace afterwards. No reshaping guess."""
    lines = lf.decode("ascii").split("\n")
    _require(len(lines) >= 6 + NROWS, f"{name}: short file")
    header = lines[:6]
    parts = [h.split() for h in header]
    _require(all(len(p) == 2 for p in parts) and [p[0].lower() for p in parts]
             == ["ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"],
             f"{name}: header is not the native six 'key value' records")
    try:
        values = {p[0].lower(): float(p[1]) for p in parts}
    except ValueError:
        raise PrepareError(f"{name}: non-numeric header value") from None
    _require((values["nrows"], values["ncols"], values["cellsize"]) == (NROWS, NCOLS, CELLSIZE),
             f"{name}: grid {values['nrows']} x {values['ncols']} @ {values['cellsize']} is not 35 x 18 @ 1 m")
    tokens = []
    for r, line in enumerate(lines[6:6 + NROWS], start=1):
        row = line.split()
        _require(len(row) == NCOLS, f"{name}: data record {r} holds {len(row)} values, header declares {NCOLS}")
        tokens += row
    _require(not "".join(lines[6 + NROWS:]).strip(), f"{name}: bytes after the declared rows")
    for t in tokens:
        _require(R._NUMBER.match(t) is not None and math.isfinite(float(t)), f"{name}: value {t!r} is not a plain number")
    return header, values, tokens


def layout(header: list[str], tokens: list[str]) -> bytes:
    _require(len(tokens) == NROWS * NCOLS, "internal error: token count")
    rows = [" ".join(tokens[r * NCOLS:(r + 1) * NCOLS]) for r in range(NROWS)]
    return ("\n".join(list(header) + rows) + "\n").encode("ascii")


def _interior(i: int) -> bool:
    return 0 < i // NCOLS < NROWS - 1 and 0 < i % NCOLS < NCOLS - 1


def _nf(i: int) -> list[int]:  # north-first 1-based (row, col)
    return [i // NCOLS + 1, i % NCOLS + 1]


def _index(row_1based: int, col_1based: int) -> int:
    return (row_1based - 1) * NCOLS + (col_1based - 1)


def masked_constant(token: str, active: list[bool]) -> list[str]:
    """`token` on every active interior and ring cell, -9999 on every inactive interior cell (the strict masked policy)."""
    return [MARKER if _interior(i) and not active[i] else token for i in range(NROWS * NCOLS)]


# ----------------------------------------------------------------------------- composition / forcing
def grain_composition() -> dict:
    """Mean over the 3 samples of the incremental class fractions of the transcribed cumulative percentages; must equal
    the sheet's stored `ave` column to 1e-15 per class and close to 1e-12. Classes phi_1 (finest) .. phi_6."""
    incremental = {}
    for sample, cum in GRAIN_CUMULATIVE_PERCENT.items():
        _require(len(cum) == 6 and all(b >= a for a, b in zip((0.0,) + cum, cum)) and cum[-1] == 100.0,
                 f"{sample}: cumulative percentages are not non-decreasing to 100")
        incremental[sample] = [b - a for a, b in zip((0.0,) + cum[:-1], cum)]
    recomputed = [math.fsum(incremental[s][k] for s in incremental) / 3.0 / 100.0 for k in range(6)]
    _require(all(abs(a - b) <= 1e-15 for a, b in zip(recomputed, GRAIN_SHEET_AVE)),
             f"recomputed means {recomputed} differ from the sheet's stored ave {GRAIN_SHEET_AVE}")
    total = math.fsum(GRAIN_SHEET_AVE)
    _require(abs(total - 1.0) <= 1e-12 and all(0.0 <= v <= 1.0 for v in GRAIN_SHEET_AVE), "grain means do not close")
    return {"source_file": f"{GROUP}/{GRAIN_XLS}", "class_upper_limits_mm": list(GRAIN_LIMITS_MM),
            "cumulative_percent_by_sample": {k: list(v) for k, v in GRAIN_CUMULATIVE_PERCENT.items()},
            "incremental_percent_by_sample": incremental,
            "formula": "phi_k = mean over samples of (cum_k - cum_{k-1}) / 100, cum_0 = 0",
            "recomputed": recomputed, "sheet_stored_ave": list(GRAIN_SHEET_AVE),
            "written_tokens": [repr(v) for v in GRAIN_SHEET_AVE], "sum_fsum": total,
            "transcription": "Root extraction with the task-local pinned xlrd 2.0.2 wheel (spreadsheet_extract.json); "
                             "no spreadsheet parser in this preparer; the source file identity is manifest-verified",
            "status": "uniform plot-mean composition from the supplied sample data (no spatial grain map exists); "
                      "the native v1.2.3 pavement rescaling then varies the effective fractions by pavement"}


def rainfall() -> tuple[bytes, dict]:
    start, records = PC.native_rain_records(RAIN_BYTES)
    _require(start == 0.0 and records == [(RAIN_DURATION_S, RAIN_MM_H), (STORMLENGTH_S, 0.0)],
             "internal error: the declared rectangle does not parse natively as intended")
    data, rec = PC.normalize_rain(RAIN_FILE, RAIN_BYTES)
    _require(data == RAIN_BYTES, "internal error: the native-format normalizer would change the declared rainfall")
    rec.update(file=RAIN_FILE, xml_key="rainfall_data", sha256=sha(data), origin="DECLARED (generated): user-selected "
               "rectangle", source=FORCING_SOURCE, intervals_s=[RAIN_DURATION_S, STORMLENGTH_S - RAIN_DURATION_S],
               intensities_mm_h=[RAIN_MM_H, 0.0],
               interpretation="native Set_rain_xml: record (t_k, i_k) is the intensity over (t_{k-1}, t_k]; rain "
                              "depth 97 x 1200 / 3600 = 32.333 mm")
    return data, rec


# ----------------------------------------------------------------------------- XML
def xml_edits() -> list[tuple[str, str, str]]:
    edits = [("input_folder", '<input_folder value=".\\Input\\input_p1\\" />', f'<input_folder value="./Input/{CASE}/" />'),
             ("output_folder", '<output_folder value=".\\Output\\" />', '<output_folder value="./Output/" />'),
             ("finalInfiltrationRateDistribution", '<finalInfiltrationRateDistribution value="normal" />',
              '<finalInfiltrationRateDistribution value="deterministic" />')]
    for tag, old, new in (("dem", "p1dem.asc", DEM), ("rainfall_data", "p1_01_08_06.dat", RAIN_FILE),
                          ("rainfall-scaling_map", "rm_new.asc", RM), ("vegetation-cover_map", "p1vegcover.asc", VEG),
                          ("pavement_map", "p1pavcoverveg.asc", PAVE), ("surface-type_map", "p1_surface_type.asc", STYPE),
                          ("final_infiltration_map", "p1ksat290806.asc", ""),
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
             "initial_soil-moisture_map": "", "final_infiltration_map": ""}
    for tag, value in fixed.items():
        _require(tree.find(tag) is not None and tree.find(tag).get("value") == value,
                 f"{tag} is not {value!r}; the audited standardized configuration changed")
    return out, applied


# ----------------------------------------------------------------------------- driver
def plan(source: Path = R.DEFAULT_SOURCE, manifest: Path = R.DEFAULT_MANIFEST, reference: Path = P1.DEFAULT_REFERENCE,
         old_upstream: Path = P1.DEFAULT_UPSTREAM, old_manifest: Path = P1.DEFAULT_MANIFEST) -> dict:
    """Every check and every derived byte; writes nothing."""
    source, reference, old_upstream = Path(source).resolve(), Path(reference).resolve(), Path(old_upstream).resolve()
    verify_snapshot(source, manifest)
    xml, edits = effective_xml((reference / "mahleran_input.xml").read_bytes())
    parsed, srcs = {}, {}
    for name in (DEM_RAW, RAIN_RAW, PAVE_RAW, VEG_RAW, CUTSINKS_RAW):
        raw, srcs[name] = _raw(source, name)
        lf = P1.lf_normalize(name, raw)
        parsed[name] = (lf, *parse_grid(name, lf))
    dem_lf, dem_header, dem_h, dem = parsed[DEM_RAW]
    for name, (_lf, _hdr, h, _t) in parsed.items():
        for key in ("ncols", "nrows", "xllcorner", "yllcorner", "cellsize"):
            _require(h[key] == dem_h[key], f"{name}: header {key} {h[key]} differs from the DEM's {dem_h[key]}")
    want_nodata = {DEM_RAW: -9999.0, RAIN_RAW: -9999.0, PAVE_RAW: PAVE_MARKER, VEG_RAW: PAVE_MARKER, CUTSINKS_RAW: PAVE_MARKER}
    for name, nodata in want_nodata.items():
        _require(parsed[name][2]["nodata_value"] == nodata, f"{name}: header nodata is not the audited {nodata}")
    rain, pave = parsed[RAIN_RAW][3], parsed[PAVE_RAW][3]
    dem_missing = [float(t) == -9999.0 for t in dem]
    _require(sum(not m for m in dem_missing) == EXPECTED["dem_valid"], "DEM valid-height count is not the audited 598")
    _require(all(float(t) in (1.0, -9999.0) for t in rain), "rain mask holds a value other than 1 or -9999")
    pave_missing = [float(t) == PAVE_MARKER for t in pave]
    _require(all(m or 0.0 <= float(t) <= 100.0 for t, m in zip(pave, pave_missing)), "a pavement value outside 0..100")
    rain_active = [_interior(i) and float(t) > 0.0 for i, t in enumerate(rain)]
    _require(sum(rain_active) == EXPECTED["rain_active_interior"], f"raw rain mask has {sum(rain_active)} active interior cells")
    _require(not any(a and m for a, m in zip(rain_active, dem_missing)), "a rain-active interior cell has no DEM height")
    excluded = [i for i in range(NROWS * NCOLS) if rain_active[i] and pave_missing[i]]
    _require(excluded == sorted(_index(r, c) for r, c in EXCLUDED_NORTH_FIRST_1BASED),
             f"rain-active cells without pavement are {[_nf(i) for i in excluded]}, not the selected "
             f"{list(EXCLUDED_NORTH_FIRST_1BASED)}")
    active = [a and i not in excluded for i, a in enumerate(rain_active)]
    counts = {"rain_active_interior": sum(rain_active), "n_active": sum(active),
              "n_inactive_interior": N_INTERIOR - sum(active), "dem_valid": sum(not m for m in dem_missing)}
    _require(counts == EXPECTED, f"shared-mask census {counts} differs from the selection {EXPECTED}")

    files, records = {}, []

    def add(fname: str, data: bytes, rec: dict) -> None:
        _require(fname not in files, f"{fname} written twice")
        files[fname] = data
        records.append({**rec, "file": fname, "sha256": sha(data)})

    _require(P1.read_ascii_grid(DEM, dem_lf)[1:3] == (NROWS, NCOLS), "DEM does not pass the accepted strict reader")
    add(DEM, dem_lf, {"xml_key": "dem", "source": srcs[DEM_RAW],
                      "origin": "upstream, CRLF->LF only; every token and header record verbatim (raw NoData -9999 kept; "
                                "no padding, extrapolation, smoothing, rotation or sink carving)",
                      "valid_heights": counts["dem_valid"],
                      "nodata_cells_north_first_1based": [_nf(i) for i, m in enumerate(dem_missing) if m]})
    rm_tokens = [MARKER if i in excluded else t for i, t in enumerate(rain)]
    add(RM, layout(dem_header, rm_tokens),
        {"xml_key": "rainfall-scaling_map", "source": srcs[RAIN_RAW],
         "origin": "SHARED mask: supplied 1 m rainmask tokens verbatim except the 2 selected cells -> -9999; DEM header",
         "changed_cells": [{"north_first_1based": _nf(i), "from": rain[i], "to": MARKER} for i in excluded],
         "rule": "rain-active interior cells with no pavement value become inactive (user selection)"})
    marker_changes, inactive_changes = [], []
    pave_tokens = []
    for i, t in enumerate(pave):
        if pave_missing[i]:
            marker_changes.append(i)
            pave_tokens.append(MARKER)
        elif _interior(i) and not active[i]:
            inactive_changes.append({"north_first_1based": _nf(i), "from": t, "to": MARKER})
            pave_tokens.append(MARKER)
        else:
            pave_tokens.append(t)
    _require(all(not pave_missing[i] for i in range(NROWS * NCOLS) if active[i]), "an active cell has no pavement")
    add(PAVE, layout(dem_header, pave_tokens),
        {"xml_key": "pavement_map", "source": srcs[PAVE_RAW],
         "origin": "supplied 1 m pavement: NoData marker -999 -> -9999, valid values on inactive interior cells -> -9999, "
                   "active and ring values verbatim; DEM header (raw header declares NoData -999)",
         "nodata_marker_normalized": {"from": "-999 (header) / tokens equal to -999", "to": MARKER,
                                      "n_tokens": len(marker_changes),
                                      "north_first_1based": [_nf(i) for i in marker_changes]},
         "inactive_interior_valid_values_set_to_nodata": inactive_changes,
         "active_values_changed": 0})
    theta_token, theta_src = R.plot1_theta_sat(old_upstream, Path(old_manifest))
    add(THETA, layout(dem_header, masked_constant(theta_token, active)),
        {"xml_key": "saturated_soil-moisture_map", "source": theta_src,
         "origin": f"STANDARDIZED (derived): Plot1 thetasat39.asc token {theta_token}; -9999 on inactive interior"})
    composition = grain_composition()
    _graw, grain_src = _raw(source, GRAIN_XLS)
    composition["source"] = grain_src
    for k, (fname, token) in enumerate(zip(PHI, composition["written_tokens"]), start=1):
        add(fname, layout(dem_header, masked_constant(token, active)),
            {"xml_key": f"phi_{k}", "source": grain_src,
             "origin": f"DERIVED: uniform phi_{k} = {token} (3-sample mean of grain_size data.xls); -9999 on inactive "
                       "interior"})
    add(VEG, layout(dem_header, ["0"] * (NROWS * NCOLS)),
        {"xml_key": "vegetation-cover_map", "replaced_source": srcs[VEG_RAW],
         "origin": "STANDARDIZED (derived): every cell 0 percent (replaces the supplied 1 m vegetation map, as Wise)"})
    add(STYPE, layout(dem_header, ["1"] * (NROWS * NCOLS)),
        {"xml_key": "surface-type_map", "origin": "STANDARDIZED (derived): every cell surface type 1 (Plot1 XML)"})
    rain_data, rain_rec = rainfall()
    files[RAIN_FILE] = rain_data
    records.append(rain_rec)
    refs = P1.referenced_files(xml)
    _require(set(refs.values()) == set(files), f"XML references {sorted(set(refs.values()))} != staged {sorted(files)}")
    cut = parsed[CUTSINKS_RAW][3]
    cut_missing = [float(t) in (-9999.0, PAVE_MARKER) for t in cut]  # the cutsinks file holds both markers
    cut_changed = [i for i in range(NROWS * NCOLS) if not dem_missing[i] and not cut_missing[i]
                   and float(cut[i]) != float(dem[i])]
    cut_removed = [i for i in range(NROWS * NCOLS) if not dem_missing[i] and cut_missing[i]]
    cut_added = [i for i in range(NROWS * NCOLS) if dem_missing[i] and not cut_missing[i]]
    inactive_cells = [i for i in range(NROWS * NCOLS) if _interior(i) and not active[i]]
    return {"xml": xml, "edits": edits, "files": files, "records": records, "grain_composition": composition,
            "active": {**counts, "area_m2": counts["n_active"] * CELLSIZE * CELLSIZE,
                       "full_field_cells": NROWS * NCOLS, "native_interior_cells": N_INTERIOR,
                       "excluded_cells_north_first_1based": [_nf(i) for i in excluded],
                       "inactive_interior_north_first_1based": [_nf(i) for i in inactive_cells],
                       "inactive_with_dem_height": sum(not dem_missing[i] for i in inactive_cells),
                       "ring_rain_mask_nonnegative_cells": sum(not _interior(i) and float(rain[i]) > 0.0
                                                               for i in range(NROWS * NCOLS)),
                       "rule": "interior cell active <=> shared rain mask value != -9999"},
            "audit": {"cutsinks_comparison": "NOT selected; audit only: each cell of the selected raw DEM vs the supplied "
                                             "1 m cutsinks file (markers -9999 and -999 both treated as NoData)",
                      "cutsinks_valid_heights_changed": len(cut_changed),
                      "cutsinks_changed_north_first_1based": [_nf(i) for i in cut_changed],
                      "cutsinks_valid_heights_removed": len(cut_removed),
                      "cutsinks_removed_north_first_1based": [_nf(i) for i in cut_removed],
                      "cutsinks_heights_added": len(cut_added),
                      "cutsinks_added_north_first_1based": [_nf(i) for i in cut_added],
                      "not_adopted": NOT_ADOPTED,
                      "boundary_semantics": "native rmask < 0 cells (ring or inactive interior) are export receivers; "
                                            "NoData heights are skipped as receivers (topog_attrib); ring cells with "
                                            "rmask 1 are NOT export receivers (SYRUP's graph refuses any receiver that "
                                            "is neither active nor export; natively such water would be lost)"}}


def prepare(output: Path, build_name: str = P1.DEFAULT_LEDGER_BUILD, source: Path = R.DEFAULT_SOURCE,
            manifest: Path = R.DEFAULT_MANIFEST, reference: Path = P1.DEFAULT_REFERENCE,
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
    p = plan(source, manifest, reference, old_upstream, old_manifest)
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
            "case": f"MAHLERAN_inputs/{GROUP} {QUALIFICATION}", "qualification_scope": QUALIFICATION,
            "reference_root": str(reference), "copy_root": str(output),
            "original_sha256": reference_before, "prepared_sha256": P1.inventory(stage),
            "case_input_sha256": {f"Input/{CASE}/{n}": P1.sha(stage / "Input" / CASE / n) for n in sorted(p["files"])},
            "upstream": {"repository": PC.UPSTREAM_REPOSITORY, "commit": R.UPSTREAM_COMMIT, "tree": R.UPSTREAM_TREE,
                         "group": GROUP, "case": CASE, "snapshot_source": str(source), "manifest": str(manifest),
                         "manifest_sha256": MANIFEST_SHA256, "file_count": R.SNAPSHOT_FILE_COUNT,
                         "expanded_bytes": R.SNAPSHOT_EXPANDED_BYTES, "archive_sha256": R.SNAPSHOT_ARCHIVE_SHA256,
                         "group_file_count": GROUP_FILE_COUNT, "raw_inputs_used": sorted(RAW_INPUTS)},
            "standardization_sources": {"old_upstream": str(Path(old_upstream).resolve()),
                                        "old_manifest": str(Path(old_manifest).resolve()),
                                        "old_manifest_sha256": P1.MANIFEST_SHA256, "old_commit": P1.UPSTREAM_COMMIT},
            "root_xml_sha256": P1.ROOT_XML_SHA256, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
            "inputs": p["records"], "active_mask": p["active"], "grain_composition": p["grain_composition"],
            "forcing": FORCING_SOURCE, "audit": p["audit"],
            "parameters": {"build": build_name, "rain_mm_h": RAIN_MM_H, "rain_duration_s": RAIN_DURATION_S,
                           "stormlength_s": STORMLENGTH_S, "time_step_s": 1.0},
            "standardized_assumptions": STANDARDIZED_ASSUMPTIONS,
            "build": P1.current_build_record(build_name, pin, info, source_root,
                                             source_change="inherited: dry-cell raindrop detachment/splash disabled; "
                                                           "wet branch unchanged; local rain index corrected "
                                                           "(infilt.for:71)"),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (declared derived map)", "pavement": "supplied 1 m map",
                                 "direct_dry_splash": "disabled (inherited build)", "rain_assisted_wet_detachment": "enabled",
                                 "window": "3000 s = 1200 s rain + 1800 s recession (not a flow-complete claim)"},
            "preparer": {"prepare_shrubland.py": P1.sha(Path(__file__).resolve()), "prepare_remo.py": P1.sha(Path(R.__file__)),
                         "prepare_p1.py": P1.sha(Path(P1.__file__)), "prepare_companion.py": P1.sha(Path(PC.__file__))},
            "limits": ["run_mahleran.py inventories Input/input_p1 only; run prepare_shrubland.py --check before and after",
                       "declared rectangular storm, not the observed E2 hyetograph; no field-calibration equivalence",
                       "legacy replay in SYRUP is unlimited-supply fixed-composition, not finite-bed qualification"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        _require(not output.exists(), f"output {output} appeared during preparation; refusing to replace it")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def check_prepared(prepared: Path) -> dict:
    """Strict re-verification (the REMO contract): runner inventories, the whole Input file set (which the runner copies
    and whose case folder its inventory ignores), the XML, the corrected build and its 95 copied sources, and a fresh
    re-derivation from the pinned raw snapshot that must reproduce every staged byte and input record."""
    prepared = Path(prepared).resolve()
    m = json.loads((prepared / "benchmark_manifest.json").read_text())
    _require(m.get("schema") == MANIFEST_SCHEMA and m["upstream"]["case"] == CASE, "prepared tree is not a Shrubland companion")
    _require({p.name for p in prepared.iterdir()} == R.TOP_LEVEL, "prepared tree top-level entries changed")
    _require(P1.inventory(prepared) == m["prepared_sha256"], "prepared tree inventory changed")
    _require(P1.inventory(Path(m["reference_root"])) == m["original_sha256"], "reference tree changed")
    present = {p.relative_to(prepared).as_posix() for p in (prepared / "Input").rglob("*") if p.is_file()}
    _require(present == set(m["case_input_sha256"]), "case input file set changed")
    _require(all(P1.sha(prepared / n) == h for n, h in m["case_input_sha256"].items()), "case input bytes changed")
    _require(sha(prepared / "mahleran_input.xml") == m["effective_xml_sha256"], "effective XML changed")
    name = m["build"]["name"]
    pin, info, _ = P1.verify_current_build(name)
    for key, want in (("executable_sha256", pin["executable_sha256"]), ("build_json_sha256", pin["build_json_sha256"]),
                      ("dir", str(pin["build"])), ("infilt_for_sha256", P1.CORRECTED_INFILT_SHA256),
                      ("n_sources", len(info["source_sha256"]))):
        _require(m["build"].get(key) == want, f"build {key} differs from the corrected pin")
    bad = [n for n, h in info["source_sha256"].items() if P1.sha(prepared / n) != h]
    _require(not bad, f"prepared build sources differ: {bad[:5]}")
    std = m["standardization_sources"]
    p = plan(Path(m["upstream"]["snapshot_source"]), Path(m["upstream"]["manifest"]), Path(m["reference_root"]),
             Path(std["old_upstream"]), Path(std["old_manifest"]))
    _require(p["xml"] == (prepared / "mahleran_input.xml").read_bytes(), "effective XML does not re-derive")
    _require(all((prepared / "Input" / CASE / n).read_bytes() == d for n, d in p["files"].items())
             and {f"Input/{CASE}/{n}" for n in p["files"]} == present, "staged inputs do not re-derive from the snapshot")
    _require(json.loads(json.dumps(p["records"])) == m["inputs"], "input records do not re-derive")
    preparer_now = {"prepare_shrubland.py": P1.sha(Path(__file__).resolve()), "prepare_remo.py": P1.sha(Path(R.__file__)),
                    "prepare_p1.py": P1.sha(Path(P1.__file__)), "prepare_companion.py": P1.sha(Path(PC.__file__))}
    return {"case": CASE, "status": "verified", "effective_xml_sha256": m["effective_xml_sha256"], "build": name,
            "n_build_sources_verified": len(info["source_sha256"]), "rederived_from_snapshot": True,
            "preparer_unchanged_since_preparation": preparer_now == m["preparer"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, help="NEW prepared MAHLERAN tree")
    ap.add_argument("--build", choices=sorted(P1.BUILDS), default=P1.DEFAULT_LEDGER_BUILD,
                    help=f"corrected build for the NEW tree (admitted: {sorted(P1.CURRENT_BUILDS)}; historical names "
                         "are recognized only to be refused before anything is written)")
    ap.add_argument("--snapshot-source", type=Path, default=R.DEFAULT_SOURCE)
    ap.add_argument("--snapshot-manifest", type=Path, default=R.DEFAULT_MANIFEST)
    ap.add_argument("--reference", type=Path, default=P1.DEFAULT_REFERENCE)
    ap.add_argument("--audit-only", action="store_true", help="verify and print the audit; write nothing")
    ap.add_argument("--check", type=Path, help="re-verify an existing prepared Shrubland companion; write nothing")
    args = ap.parse_args(argv)
    try:
        if args.check:
            _require(args.output is None, "--check takes no --output")
            out = check_prepared(args.check)
        elif args.audit_only:
            p = plan(args.snapshot_source, args.snapshot_manifest, args.reference)
            out = {"qualification_scope": QUALIFICATION, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
                   "inputs": p["records"], "active_mask": p["active"], "grain_composition": p["grain_composition"],
                   "audit": p["audit"]}
        else:
            _require(args.output is not None, "--output is required")
            r = prepare(args.output, args.build, args.snapshot_source, args.snapshot_manifest, args.reference)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build", "active_mask")}
    except PrepareError as exc:
        print(f"prepare_shrubland refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
