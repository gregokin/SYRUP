"""Prepare, but do not run, STANDARDIZED modern-XML companions of upstream MAHLERAN_inputs input_p3 / input_p4 /
input_p2. The pinned MAHLERAN_inputs revision lacks most plot-2 files (rain and property maps); those, and ONLY
those, come from the hash-pinned authentic supplement (Mahleran_v1.2.3 commit 305bd95, `SUPPLEMENTS`), and every
staged input records its repository / revision / path (`source`). Files present upstream are always taken upstream.

Qualification scope (narrower than a plot calibration): each companion keeps the plot's actual supplied
TERRAIN, RAINFALL EVENT, six GRAIN MAPS and PAVEMENT map (plus the shared rainfall-scaling and theta_sat maps,
byte-identical to input_p1's), and otherwise uses the audited Plot1 (Laurap1, v1.2.3) hydrology, friction and
sediment coefficients exactly as the accepted input_p1 companion (`prepare_p1.py`). It therefore tests terrain,
forcing, grain composition and pavement, NOT the plot's own v1.01.4 DAT calibration: the DAT's plot-specific
values (e.g. p3/p4 friction-like row 21.05/7.62, p4 raindrop row x0.8, soil/storm rows, nutrients) cannot be
interpreted without the unavailable 1.01.4 reader and are reported (`audit_dat_vs_p1`), never migrated.
SYRUP's existing strict path accepts only these standardized coefficients (sediment_experiment refuses values
other than the transcribed Plot1 constants), so Fortran and SYRUP read identical effective settings.

Edits to the pinned root mahleran_input.xml (anything else is refused):
  input/output folders -> POSIX; finalInfiltrationRateDistribution -> deterministic (as input_p1);
  dem, rainfall_data, pavement_map, phi_1..phi_6 -> the plot's supplied files named in its DAT;
  vegetation-cover_map -> derived all-zero map; final_infiltration_map and initial_soil-moisture_map -> the
  plot's supplied maps (referenced only: the XML's use_* flags keep them INACTIVE, as for input_p1).
Unchanged: rm_new.asc, thetasat39.asc, p1_surface_type.asc (declared supplement, uniform type 1),
event runtype, update_topography=n, routing method 5, friction type 1 (constant 21.45, no dynamic friction),
5400 s, dt 1 s, KE model 2, all coefficients.

Input transformations (declared, verified): CRLF -> LF, equal to the local MAHLERAN reference copies; for the
rainfall file additionally (a) trailing whitespace-only records dropped and (b) `hh:mm:ss` times written as
`hh:mm:ss.00`, because v1.2.3 Set_rain_xml reads `(a11, 1x, a10)` and time_conv reads fixed columns. Values
are proven unchanged by parsing the result with the native fixed-column rules.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_p1 as P1  # noqa: E402  (accepted input_p1 utility: pins, builds, grid/LF helpers)
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

inventory = P1.inventory

CASES = {
    "input_p3": {"n": 3, "dem": "p3dem.asc", "rain": "p3_29_08_06.dat", "veg": "p3vegcover.asc",
                 "pave": "p3pavcoverveg.asc", "ksat": "p3ksat290806.asc", "sm": "p3sm290806drain1.asc"},
    "input_p4": {"n": 4, "dem": "p4dem.asc", "rain": "p4_29_07_06.dat", "veg": "p4vegcover.asc",
                 "pave": "p4pavcoverveg.asc", "ksat": "p4ksat290706.asc", "sm": "p4sm290706.asc"},
    "input_p2": {"n": 2, "dem": "p2dem.asc", "rain": "p2_07_09_05.dat", "veg": "p2vegcover.asc",
                 "pave": "p2pavcoverveg.asc", "ksat": "p2ksat070905a.asc", "sm": "p2sm070905wet+4.asc"},
}
UPSTREAM_REPOSITORY = "https://github.com/john-wainwright/MAHLERAN_inputs"
# Authentic supplements for files ABSENT from the pinned MAHLERAN_inputs revision. The supplement manifest is the fixed
# trust anchor (hash-pinned); files present upstream are always taken from upstream and must equal the supplement
# after LF normalization. A supplement never replaces an upstream file.
SUPPLEMENTS = {
    "input_p2": {"root": P1.SYRUP_ROOT / "cases/mahleran_inputs/supplemental/mahleran_305bd95d3212",
                 "manifest_sha256": "8aa607e82dbdb04eb00ba9b6f4748dfccf2a1600c23ceb9e91edb1269ffaa2f2",
                 "repository": "https://github.com/john-wainwright/Mahleran_v1.2.3",
                 "commit": "305bd95d32123f13708be2f9a88e42ddd45d6f28", "subdirectory": "Input/input_p2"},
}
SURFACE_TYPE_SOURCE = {"repository": "local MAHLERAN reference tree (worktree == git HEAD, audited in task A)",
                       "commit": "305bd95d32123f13708be2f9a88e42ddd45d6f28", "path": "Input/input_p1/p1_surface_type.asc",
                       "role": "declared supplement: required by v1.2.3, absent from MAHLERAN_inputs"}
SHARED = {"rainfall-scaling_map": "rm_new.asc", "saturated_soil-moisture_map": "thetasat39.asc"}
QUALIFICATION = ("standardized modern-XML companion: plot terrain, rainfall, grain maps and pavement with Plot1 "
                 "(Laurap1) hydrology/friction/sediment coefficients; plot DAT calibration NOT represented; "
                 "not a v1.01.4 DAT reproduction")
_TIME = re.compile(r"^\d\d:\d\d:\d\d(\.\d\d)?$")


def spec(case: str) -> dict:
    _require(case in CASES, f"unsupported case {case!r}; this utility prepares only {sorted(CASES)}")
    s = dict(CASES[case])
    s["veg_zero"] = s["veg"].replace(".asc", "_zero.asc")
    s["phi"] = [f"plot{s['n']}_phi{k}.asc" for k in range(1, 7)]
    return s


# ----------------------------------------------------------------------------- upstream identity
def verify_upstream(upstream: Path, manifest_path: Path, case: str) -> dict:
    raw = manifest_path.read_bytes()
    _require(sha(raw) == P1.MANIFEST_SHA256, f"source manifest {manifest_path} hash differs from the pin")
    manifest = json.loads(raw)
    _require(manifest.get("commit") == P1.UPSTREAM_COMMIT, "manifest is not the pinned upstream commit")
    listed = {k[len(case) + 1:]: v for k, v in manifest["files"].items() if k.startswith(case + "/")}
    present = {str(p.relative_to(upstream / case)) for p in (upstream / case).rglob("*") if p.is_file()}
    _require(present == set(listed), f"upstream {case} files differ from manifest: "
             f"extra {sorted(present - set(listed))}, missing {sorted(set(listed) - present)}")
    for name, rec in listed.items():
        data = (upstream / case / name).read_bytes()
        _require(len(data) == rec["bytes"] and sha(data) == rec["sha256"], f"upstream {case}/{name} changed")
    return listed


def verify_supplement(case: str, root: Path | None = None) -> tuple[dict, dict, Path]:
    """Bind the pinned supplement manifest, its declared repository/commit/subdirectory and every file in it (no
    extra or missing files). Returns (pin, listed files, case folder)."""
    _require(case in SUPPLEMENTS, f"{case} has no declared supplement")
    pin = SUPPLEMENTS[case]
    root = Path(root or pin["root"]).resolve()
    raw = (root / "source_manifest.json").read_bytes()
    _require(sha(raw) == pin["manifest_sha256"], f"supplement manifest {root} hash differs from the pin")
    manifest = json.loads(raw)
    for key in ("repository", "commit"):
        _require(manifest.get(key) == pin[key], f"supplement manifest {key} is not the pinned {pin[key]}")
    _require(manifest.get("source_subdirectory") == pin["subdirectory"], "supplement subdirectory differs from the pin")
    folder = root / case
    listed = manifest["files"]
    present = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    _require(present == set(listed), f"supplement {case} files differ from its manifest: extra "
             f"{sorted(present - set(listed))}, missing {sorted(set(listed) - present)}")
    for name, rec in listed.items():
        data = (folder / name).read_bytes()
        _require(len(data) == rec["bytes"] and sha(data) == rec["sha256"], f"supplement {case}/{name} changed")
    return pin, listed, folder


def _sources(case: str, upstream: Path, manifest: Path, supplement_root: Path | None):
    """Per-file source resolver: upstream if the pinned MAHLERAN_inputs revision has the file, else the pinned
    authentic supplement; anything else is refused. Shared files must agree after LF normalization."""
    listed = verify_upstream(upstream, manifest, case)
    supp = verify_supplement(case, supplement_root) if case in SUPPLEMENTS else None
    if supp is not None:
        pin, sfiles, folder = supp
        for name in sorted(set(listed) & set(sfiles)):
            _require(P1.lf_normalize(name, (upstream / case / name).read_bytes()) == (folder / name).read_bytes(),
                     f"{name}: upstream (LF) and supplement differ; refusing to choose")

    def get(fname: str) -> tuple[bytes, dict, str]:
        if fname in listed:
            data = (upstream / case / fname).read_bytes()
            return data, {"repository": UPSTREAM_REPOSITORY, "commit": P1.UPSTREAM_COMMIT, "path": f"{case}/{fname}",
                          "sha256": sha(data), "role": "original upstream"}, "upstream"
        _require(supp is not None and fname in supp[1],
                 f"{fname} is neither in upstream {case} nor in a pinned supplement")
        pin, sfiles, folder = supp
        data = (folder / fname).read_bytes()
        return data, {"repository": pin["repository"], "commit": pin["commit"],
                      "path": f"{pin['subdirectory']}/{fname}", "sha256": sha(data),
                      "git_blob_sha1": sfiles[fname].get("git_blob_sha1"),
                      "role": "authentic supplement: absent from the pinned MAHLERAN_inputs revision"}, "supplement"
    return get, (None if supp is None else {"repository": supp[0]["repository"], "commit": supp[0]["commit"],
                                             "manifest": str(Path(supp[2]).parent / "source_manifest.json"),
                                             "manifest_sha256": supp[0]["manifest_sha256"]})


# ----------------------------------------------------------------------------- rainfall format
def native_rain_records(data: bytes) -> tuple[float, list[tuple[float, float]]]:
    """Parse as v1.2.3 Set_rain_xml/time_conv do: start '(a11)', records '(a11, 1x, a10)', time from columns
    1-2, 4-5, 7-11. Strict: a field that is not a plain number is refused (the native parser would garble it)."""
    lines = data.decode("ascii").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]

    def tconv(a: str) -> float:
        a = a.ljust(11)
        _require(a[2] == ":" and a[5] == ":", f"rain time {a!r} is not hh:mm:ss")
        try:
            return float(a[0:2]) * 3600.0 + float(a[3:5]) * 60.0 + float(a[6:11])
        except ValueError:
            raise PrepareError(f"rain time {a!r} misread by the native fixed-column parser") from None

    start = tconv(lines[0][:11])
    records = []
    for ln in lines[1:]:
        try:
            records.append((tconv(ln[:11]), float(ln[12:22])))
        except ValueError:
            raise PrepareError(f"rain record {ln!r} misread by the native (a11,1x,a10) format") from None
        _require(ln[11:12] == " " and not ln[22:].strip(), f"rain record {ln!r} not in (a11,1x,a10) layout")
    return start, records


def normalize_rain(name: str, original: bytes) -> tuple[bytes, dict]:
    """CRLF->LF, drop trailing whitespace-only records, write hh:mm:ss as hh:mm:ss.00. Refuses anything else."""
    text = P1.lf_normalize(name, original).decode("ascii")
    lines = (text[:-1] if text.endswith("\n") else text).split("\n")
    n_records = len(lines)
    while lines and not lines[-1].strip():
        lines.pop()
    _require(all(ln.strip() for ln in lines), f"{name}: blank record inside the rainfall series")
    tokens = [ln.split() for ln in lines]
    _require(len(tokens[0]) == 1 and all(len(t) == 2 for t in tokens[1:]), f"{name}: unexpected record layout")
    out, padded = [], 0
    for t in tokens:
        _require(_TIME.match(t[0]) is not None, f"{name}: time {t[0]!r} is not hh:mm:ss[.ss]")
        tm = t[0] if len(t[0]) == 11 else t[0] + ".00"
        padded += tm != t[0]
        if len(t) == 2:
            _require(len(t[1]) <= 10, f"{name}: intensity {t[1]!r} exceeds the native a10 field")
            float(t[1])
            out.append(f"{tm} {t[1]}")
        else:
            out.append(tm)
    data = ("\n".join(out) + "\n").encode("ascii")
    intended = [(t[0], float(t[1])) for t in tokens[1:]]
    start, records = native_rain_records(data)

    def secs(tok: str) -> float:
        h, m, s = tok.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    _require(start == secs(tokens[0][0]) and records == [(secs(a), b) for a, b in intended],
             f"{name}: normalized rainfall does not reproduce the supplied times/intensities")
    durations = [b - a for a, b in zip([start] + [r[0] for r in records[:-1]], [r[0] for r in records])]
    _require(all(d > 0 for d in durations), f"{name}: rainfall times not increasing (midnight crossing unsupported)")
    depth_mm = sum(d * r[1] / 3600.0 for d, r in zip(durations, records))
    return data, {"trailing_blank_records_dropped": n_records - len(lines),
                  "times_padded_to_hh_mm_ss_ss": padded, "n_intervals": len(records),
                  "duration_s": records[-1][0] - start, "depth_mm": depth_mm,
                  "native_parse_of_original": _native_parse_status(original)}


def _native_parse_status(original: bytes) -> str:
    try:
        native_rain_records(original.replace(b"\r\n", b"\n"))
    except (PrepareError, UnicodeDecodeError) as exc:
        return f"REFUSED as supplied: {exc}"
    return "parses as supplied"


# ----------------------------------------------------------------------------- XML
def xml_edits(case: str) -> list[tuple[str, str, str]]:
    s = spec(case)
    edits = [("input_folder", '<input_folder value=".\\Input\\input_p1\\" />', f'<input_folder value="./Input/{case}/" />'),
             ("output_folder", '<output_folder value=".\\Output\\" />', '<output_folder value="./Output/" />'),
             ("finalInfiltrationRateDistribution", '<finalInfiltrationRateDistribution value="normal" />',
              '<finalInfiltrationRateDistribution value="deterministic" />')]
    for tag, old, key in (("dem", "p1dem.asc", "dem"), ("rainfall_data", "p1_01_08_06.dat", "rain"),
                          ("vegetation-cover_map", "p1vegcover.asc", "veg_zero"),
                          ("pavement_map", "p1pavcoverveg.asc", "pave"),
                          ("final_infiltration_map", "p1ksat290806.asc", "ksat"),
                          ("initial_soil-moisture_map", "p1sm290905.asc", "sm")):
        edits.append((tag, f'<{tag} value="{old}" />', f'<{tag} value="{s[key]}" />'))
    edits += [(f"particle_size_map/phi_{k}", f"<phi_{k}>plot1_phi1.asc</phi_{k}>", f"<phi_{k}>{s['phi'][k - 1]}</phi_{k}>")
              for k in range(1, 7)]
    return edits


def effective_xml(root_xml: bytes, case: str) -> tuple[bytes, list[dict]]:
    _require(sha(root_xml) == P1.ROOT_XML_SHA256, "reference root mahleran_input.xml differs from the audited pin")
    text, applied = root_xml.decode("utf-8"), []
    for label, old, new in xml_edits(case):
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
    for tag, value in {**P1.FIXED_SETTINGS, "friction_factor_type": "1", "use_final_infiltration_map": "false",
                       "use_initial_soil_moisture_map": "false", "number_of_surface_types": "1"}.items():
        _require(tree.find(tag) is not None and tree.find(tag).get("value") == value,
                 f"{tag} is not {value!r}; the audited standardized configuration changed")
    return out, applied


# ----------------------------------------------------------------------------- DAT audit
def audit_dat_vs_p1(upstream: Path, case: str) -> dict:
    """Line-by-line difference of the plot DAT from input_p1's (whose XML companion is the standard).
    File-name lines are used to select maps; every differing numeric line is UNREPRESENTED."""
    read = lambda c: P1.lf_normalize("dat", (upstream / c / "mahleran_input.dat").read_bytes()).decode("latin-1").splitlines()  # noqa: E731
    p1, plot = read("input_p1"), read(case)
    _require(plot[0].strip() == "Parameter specification for Mahleran Version 1.01.4", "unexpected DAT header")
    _require(len(plot) == len(p1), "DAT line count differs from input_p1; refusing position-based audit")
    s = spec(case)
    selected_names = {s["dem"][:-4], s["veg"][:-4], s["rain"], s["ksat"][:-4], s["pave"][:-4], s["sm"][:-4]}
    selected_names |= {p[:-4] for p in s["phi"]}
    stripped = {ln.strip() for ln in plot}
    _require(selected_names <= stripped, f"DAT does not name {sorted(selected_names - stripped)}")
    def same(a: str, b: str) -> bool:
        ta, tb = a.split(), b.split()
        if ta == tb:
            return True
        try:
            return len(ta) == len(tb) and all(P1._num(x) == P1._num(y) for x, y in zip(ta, tb))
        except ValueError:
            return False

    differing, selected = [], []
    for i, (a, b) in enumerate(zip(p1, plot), start=1):
        if same(a, b):
            continue
        row = {"line": i, "input_p1": a.strip(), case: b.strip()}
        (selected if b.strip() in selected_names | {f"./Input/{case}/"} else differing).append(row)
    return {"status": "audit only; v1.01.4 reader unavailable; numeric DAT differences are NOT represented",
            "file_name_lines_used_for_map_selection": selected,
            "unrepresented_numeric_differences_from_input_p1": differing}


# ----------------------------------------------------------------------------- driver
def plan(case: str, upstream: Path, manifest: Path, reference: Path, supplement_root: Path | None = None) -> dict:
    s = spec(case)
    get, supplement = _sources(case, upstream, manifest, supplement_root)
    root_xml = (reference / "mahleran_input.xml").read_bytes()
    xml, edits = effective_xml(root_xml, case)
    refs = P1.referenced_files(xml)
    files, records = {}, []
    for key, fname in sorted(refs.items()):
        local = reference / "Input" / case / fname
        if fname == P1.SURFACE_TYPE:
            data = (reference / "Input/input_p1" / fname).read_bytes()
            _require(sha(data) == P1.SURFACE_TYPE_SHA256, f"{fname}: reference supplement differs from pin")
            rec = {"origin": "MAHLERAN reference input_p1 supplement (uniform type 1; absent upstream)",
                   "source": {**SURFACE_TYPE_SOURCE, "sha256": sha(data)}}
        elif fname == s["veg_zero"]:
            veg_original, veg_source, veg_kind = get(s["veg"])
            src = P1.lf_normalize(s["veg"], veg_original)
            data = P1.zero_vegetation(src)
            n_lines = len([ln for ln in src.split(b"\n") if ln.strip()])
            rec = {"origin": f"derived: every declared cell of {veg_kind} {s['veg']} -> 0",
                   f"{veg_kind}_sha256": veg_source["sha256"], "source": veg_source,
                   "source_nonblank_lines_beyond_declared_rows": n_lines - 6 - len(P1.read_ascii_grid(s["veg"], src)[3])}
        else:
            original, source, kind = get(fname)
            lf = P1.lf_normalize(fname, original)
            _require(local.is_file() and local.read_bytes() == lf,
                     f"{fname}: LF-normalized {kind} bytes differ from the reference copy")
            label = "upstream, CRLF->LF" if kind == "upstream" else "authentic supplement, LF (CRLF->LF no-op check)"
            rec = {"origin": label, f"{kind}_sha256": sha(original), "equals_reference_copy": True, "source": source}
            data = lf
            if fname == s["rain"]:
                data, rain = normalize_rain(fname, original)
                rec.update(origin=f"{label} + native-format normalization", rainfall=rain)
            elif fname.endswith(".asc"):
                P1.read_ascii_grid(fname, data)
            if key in SHARED:
                _require(SHARED[key] == fname and data == P1.lf_normalize(fname, (upstream / "input_p1" / fname).read_bytes()),
                         f"{fname}: shared map differs from input_p1's")
        rec.update(xml_key=key, file=fname, sha256=sha(data),
                   active_in_v123=key not in ("final_infiltration_map", "initial_soil-moisture_map"))
        _require(fname not in files or files[fname] == data, f"{fname} referenced with different content")
        files[fname] = data
        records.append(rec)
    shapes = {n: [h.split()[1] for h in P1.read_ascii_grid(n, d)[0][:2]] + [float(P1.read_ascii_grid(n, d)[0][4].split()[1])]
              for n, d in files.items() if n.endswith(".asc")}
    _require(len({json.dumps(v) for v in shapes.values()}) == 1 and next(iter(shapes.values())) == ["22", "62", 0.5],
             f"raster geometry is not the Plot1 22x62 0.5 m grid: {shapes}")
    return {"xml": xml, "edits": edits, "files": files, "records": records, "supplement": supplement,
            "dat_audit": audit_dat_vs_p1(upstream, case)}


def prepare(case: str, output: Path, build_name: str = P1.DEFAULT_LEDGER_BUILD, upstream: Path = P1.DEFAULT_UPSTREAM,
            manifest: Path = P1.DEFAULT_MANIFEST, reference: Path = P1.DEFAULT_REFERENCE,
            supplement_root: Path | None = None) -> dict:
    spec(case)
    output, upstream, reference = output.resolve(), upstream.resolve(), reference.resolve()
    pin, info, source_root = P1.verify_current_build(build_name)  # historical/uncorrected builds refused before writing
    forbidden = [reference, upstream, *P1.CASE_TREES, pin["build"], source_root]
    if case in SUPPLEMENTS:
        forbidden.append(Path(supplement_root or SUPPLEMENTS[case]["root"]))
    _require(not output.exists(), f"output {output} exists; a NEW directory is required")
    _require(not any(output.is_relative_to(r.resolve()) or r.resolve().is_relative_to(output) for r in forbidden),
             "output overlaps a reference, input, case or build tree")
    reference_before = inventory(reference)
    p = plan(case, upstream, manifest, reference, supplement_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        shutil.copytree(source_root / "src", stage / "src")
        shutil.copytree(source_root / "nbproject", stage / "nbproject")
        shutil.copy2(source_root / "Makefile", stage / "Makefile")
        bad = [n for n, h in info["source_sha256"].items() if sha(stage / n) != h]
        _require(not bad, f"copied sources differ from the build receipt: {bad[:5]}")
        (stage / "mahleran_input.xml").write_bytes(p["xml"])
        # run_mahleran.py's inventory() covers Input/input_p1 only; the case folder is bound explicitly below.
        (stage / "Input" / case).mkdir(parents=True)
        for fname, data in p["files"].items():
            (stage / "Input" / case / fname).write_bytes(data)
        (stage / "Output").mkdir()
        _require(inventory(reference) == reference_before, "reference tree changed during preparation")
        case_inputs = {f"Input/{case}/{n}": sha(stage / "Input" / case / n) for n in sorted(p["files"])}
        report = {
            "status": "prepared, no storm executed; independent review pending",
            "case": f"MAHLERAN_inputs/{case} {QUALIFICATION}",
            "qualification_scope": QUALIFICATION,
            "reference_root": str(reference), "copy_root": str(output),
            "original_sha256": reference_before, "prepared_sha256": inventory(stage),
            "case_input_sha256": case_inputs,
            "upstream": {"repository": "https://github.com/john-wainwright/MAHLERAN_inputs",
                         "commit": P1.UPSTREAM_COMMIT, "case": case, "manifest": str(manifest),
                         "manifest_sha256": P1.MANIFEST_SHA256},
            "supplement": p["supplement"] or "none: every selected input is from the upstream revision "
                                             "(plus the declared p1_surface_type.asc reference supplement)",
            "root_xml_sha256": P1.ROOT_XML_SHA256, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
            "inputs": p["records"],
            "standardized_from_plot1_xml": ["infiltration (model 2, type 2, deterministic ksat 0.00025 mm/s, suction "
                                            "46.6 mm, drainage 0.05, theta0 0.25, soil 0.3 m)",
                                            "friction type 1 constant 21.45 (no dynamic friction)",
                                            "raindrop a/b/c/d/max, density 2.65, active_layer_sensitivity 1.52e-6, KE 2",
                                            "stormlength 5400 s, dt 1 s, routing method 5, D4, update_topography=n",
                                            "surface types: one (p1_surface_type.asc supplement)"],
            "build": P1.current_build_record(build_name, pin, info, source_root,
                                             source_change="inherited: dry-cell raindrop detachment/splash disabled; "
                                                           "wet branch unchanged; local rain index corrected "
                                                           "(infilt.for:71)"),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (declared derived map)", "pavement": "retained (plot map)",
                                 "direct_dry_splash": "disabled", "rain_assisted_wet_detachment": "enabled",
                                 "grain_maps": "six distinct supplied plot maps"},
            "dat_audit": p["dat_audit"],
            "limits": ["benchmarks/phase7/run_mahleran.py inventories Input/input_p1 only; verify case_input_sha256 "
                       "separately (run_companion_check below) before and after a run",
                       "legacy replay in SYRUP is unlimited-supply fixed-composition, not finite-bed qualification",
                       "plot DAT calibration unrepresented; results test terrain/forcing/grains/pavement only"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def check_prepared(prepared: Path) -> dict:
    """Re-verify a prepared companion (including its case folder, which run_mahleran.py does not inventory)."""
    m = json.loads((prepared / "benchmark_manifest.json").read_text())
    case = m["upstream"]["case"]
    _require(inventory(prepared) == m["prepared_sha256"], "prepared tree inventory changed")
    _require(inventory(Path(m["reference_root"])) == m["original_sha256"], "reference tree changed")
    present = {str(p.relative_to(prepared)) for p in (prepared / "Input" / case).rglob("*") if p.is_file()}
    _require(present == set(m["case_input_sha256"]), "case input file set changed")
    _require(all(sha(prepared / n) == h for n, h in m["case_input_sha256"].items()), "case input bytes changed")
    _require(sha(prepared / "mahleran_input.xml") == m["effective_xml_sha256"], "effective XML changed")
    return {"case": case, "status": "verified", "effective_xml_sha256": m["effective_xml_sha256"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", choices=sorted(CASES))
    ap.add_argument("--output", type=Path, help="NEW prepared MAHLERAN tree")
    ap.add_argument("--build", choices=sorted(P1.BUILDS), default=P1.DEFAULT_LEDGER_BUILD,
                    help=f"corrected build for the NEW tree (admitted: {sorted(P1.CURRENT_BUILDS)}; historical names "
                         "are recognized only to be refused before anything is written)")
    ap.add_argument("--upstream-root", type=Path, default=P1.DEFAULT_UPSTREAM)
    ap.add_argument("--manifest", type=Path, default=P1.DEFAULT_MANIFEST)
    ap.add_argument("--reference", type=Path, default=P1.DEFAULT_REFERENCE)
    ap.add_argument("--audit-only", action="store_true", help="verify and print the audit; write nothing")
    ap.add_argument("--check", type=Path, help="re-verify an existing prepared companion; write nothing")
    ap.add_argument("--supplement-root", type=Path, default=None,
                    help="override the pinned supplement root (its manifest hash is still enforced)")
    args = ap.parse_args(argv)
    try:
        if args.check:
            out = check_prepared(args.check.resolve())
        elif args.audit_only:
            _require(args.case is not None, "--case is required")
            p = plan(args.case, args.upstream_root.resolve(), args.manifest, args.reference.resolve(),
                     args.supplement_root)
            out = {"case": args.case, "qualification_scope": QUALIFICATION, "effective_xml_sha256": sha(p["xml"]),
                   "xml_edits": p["edits"], "inputs": p["records"], "dat_audit": p["dat_audit"]}
        else:
            _require(args.case is not None and args.output is not None, "--case and --output are required")
            r = prepare(args.case, args.output, args.build, args.upstream_root, args.manifest, args.reference,
                        args.supplement_root)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build")}
    except PrepareError as exc:
        print(f"prepare_companion refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
