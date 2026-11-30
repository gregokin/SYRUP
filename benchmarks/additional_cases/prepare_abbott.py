"""Prepare, but do not run, the STANDARDIZED modern-XML companion of upstream MAHLERAN_inputs Test2_Abbott_300700.

Qualification scope (narrower than the Abbott calibration): the companion keeps Abbott's actual supplied TERRAIN
(adem0402_2.asc), RAINFALL-SCALING / active mask (arm0402_2.asc), PAVEMENT (ab_pave_cal.asc), SATURATED MOISTURE
(abthetasat.asc), SIX GRAIN MAPS (ab_phi1..6.asc) and RAINFALL EVENT (300700A.dat), and otherwise uses the audited
Plot1 (Laurap1, v1.2.3) hydrology, friction and sediment coefficients exactly as the accepted plot companions
(`prepare_companion.py`). It is NOT the Abbott v1.01.4 DAT calibration: that DAT selects dynamic (feedback) friction
`ff_type 3` with four-surface-type rows, `ksave 0.01 ..`, `psiave 46.6 ..`, `soil_thick 0.30 ..`, `stormlength 1980`,
`iroute 1` and its own raindrop rows; none of them is interpreted or migrated (`audit_abbott_dat` only inventories
them and resolves the DAT's map names to files). No equivalence with the old calibration is claimed.

Edits to the pinned root mahleran_input.xml (anything else is refused):
  input/output folders -> POSIX (input ./Input/Test2_Abbott_300700/); finalInfiltrationRateDistribution ->
  deterministic; dem, rainfall_data, rainfall-scaling_map, pavement_map, saturated_soil-moisture_map -> Abbott's
  supplied files; phi_1..phi_6 -> the EFFECTIVE closed grain maps below; vegetation-cover_map and surface-type_map ->
  derived all-zero / all-type-1 maps; final_infiltration_map and initial_soil-moisture_map -> Abbott's supplied maps
  (referenced only; the XML use_* flags keep them INACTIVE, as for input_p1).
Unchanged: event runtype, update_topography=n, routing method 5, friction type 1 (constant 21.45, no dynamic
friction), dt 1 s, KE model 2, every coefficient, and stormlength 5400 s: Abbott's rain lasts 2220 s, and 5400 s is
an explicit COMMON comparison window (not an automatic flow-complete claim).

Input transformations (declared, verified, shared by Fortran and SYRUP):
  * CRLF -> LF; every upstream file used equals the local MAHLERAN reference copy after LF normalization;
  * ASCII ROW LAYOUT: Abbott rasters hold one value per line (legal for the native list-directed reader; SYRUP's
    staging demands ncols values per record). Rasters are re-laid as nrows records of ncols tokens; header records
    and every value TOKEN are kept verbatim (no value is reprinted);
  * GRAIN CLOSURE: the six supplied fractions sum to 0.9999 on every active cell (four-decimal input), outside the
    unchanged 1e-6 roundoff bound. On ACTIVE cells only, each of the six effective maps is divided by the cell's six-map
    sum and written with `%.17g`; nodata, inactive and ring tokens are verbatim. Both Fortran and SYRUP read these
    effective maps (the native pavement rescaling uses fine = 1 - gravel, so letting only MAPLE normalize would make the
    two models differ). Raw sums, factors, changed counts/values and SHA-256s are recorded; the raw archive is untouched;
    this is NOT the original unmodified input;
  * rainfall: CRLF -> LF only (times already hh:mm:ss.00); the DAT's lower-case `300700a.dat` is resolved to the unique
    supplied `300700A.dat` and the mapping recorded.
No physics, build or source is changed; an existing no-dry-splash build's 95 sources are copied and hash-checked.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_companion as PC  # noqa: E402  (accepted companion utility: upstream pin, rain format, check)
import prepare_p1 as P1  # noqa: E402
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

CASE = "Test2_Abbott_300700"
NROWS, NCOLS, CELLSIZE = 35, 19, 0.5
DEM, RM, PAVE, THETA, RAIN = "adem0402_2.asc", "arm0402_2.asc", "ab_pave_cal.asc", "abthetasat.asc", "300700A.dat"
KSAT_REF, SM_REF = "ab_inf3_300700.asc", "absm300700.asc"  # referenced, inactive (use_* false)
RAW_PHI = tuple(f"ab_phi{k}.asc" for k in range(1, 7))
EFFECTIVE_PHI = tuple(f"ab_phi{k}_closed.asc" for k in range(1, 7))
VEG_ZERO, STYPE = "ab_vegetation_zero.asc", "ab_surface_type_1.asc"
VEG_REPLACED = "ab_veg_cal.asc"  # the DAT's vegetation map (replaced by the declared zero map)
QUALIFICATION = ("standardized modern-XML companion: Abbott terrain, active mask, rainfall, closed grain maps, "
                 "pavement and theta_sat with Plot1 (Laurap1) hydrology/friction/sediment coefficients; Abbott DAT "
                 "calibration (dynamic friction etc.) NOT represented; not a v1.01.4 DAT reproduction")


# ----------------------------------------------------------------------------- rasters
def parse_raster(name: str, data: bytes) -> tuple[list[str], list[str]]:
    """(six header records, every body token) of a LF raster; exactly nrows*ncols tokens, header keys strict."""
    lines = data.decode("ascii").split("\n")
    header = lines[:6]
    keys = [h.split()[0].lower() for h in header if h.split()]
    _require(keys == ["ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"],
             f"{name}: unexpected header keys {keys}")
    ncols, nrows = int(header[0].split()[1]), int(header[1].split()[1])
    _require((nrows, ncols, float(header[4].split()[1])) == (NROWS, NCOLS, CELLSIZE),
             f"{name}: grid {nrows} x {ncols} @ {header[4].split()[1]} is not Abbott's 35 x 19 @ 0.5 m")
    tokens = " ".join(lines[6:]).split()
    _require(len(tokens) == nrows * ncols, f"{name}: {len(tokens)} values, header declares {nrows * ncols}")
    for t in tokens:
        float(t)
    return header, tokens


def layout(header: list[str], tokens: list[str]) -> bytes:
    rows = [" ".join(tokens[i * NCOLS:(i + 1) * NCOLS]) for i in range(NROWS)]
    return ("\n".join(header + rows) + "\n").encode("ascii")


def _nodata(header: list[str]) -> float:
    return float(header[5].split()[1])


def close_grain_maps(raw: dict[str, tuple[list[str], list[str]]], active_flat: list[bool]) -> tuple[dict, dict]:
    """Divide the six fractions of every ACTIVE cell by their sum (`%.17g`); everything else verbatim."""
    names = list(RAW_PHI)
    nodata = {n: _nodata(raw[n][0]) for n in names}
    values = {n: [float(t) for t in raw[n][1]] for n in names}
    out = {n: list(raw[n][1]) for n in names}
    sums, changed = [], {n: 0 for n in names}
    examples = {}
    for i, act in enumerate(active_flat):
        if not act:
            continue
        cell = [values[n][i] for n in names]
        _require(all(v != nodata[n] and 0.0 <= v <= 1.0 for v, n in zip(cell, names)),
                 f"active cell {i}: a grain fraction is nodata or outside [0, 1]")
        s = sum(cell)
        _require(abs(s - 1.0) <= 1.0e-3, f"active cell {i}: six-class sum {s} is not a four-decimal closure (|1-s| > 1e-3)")
        sums.append(s)
        for n, v in zip(names, cell):
            new = format(v / s, ".17g")
            if new != raw[n][1][i]:
                changed[n] += 1
                examples.setdefault(n, {"raw_token": raw[n][1][i], "effective_token": new})
            out[n][i] = new
    closed = [sum(float(out[n][i]) for n in names) for i, a in enumerate(active_flat) if a]
    record = {
        "rule": "active cells only: phi_k / sum(phi_1..phi_6), written %.17g; inactive, nodata and ring tokens verbatim",
        "raw_sum_unique": sorted({round(s, 12) for s in sums}), "raw_sum_min": min(sums), "raw_sum_max": max(sums),
        "factor_unique": sorted({1.0 / s for s in sums}), "n_active_cells": len(sums),
        "changed_tokens_by_map": changed, "example_change_by_map": examples,
        "effective_sum_max_abs_deviation_fp64": max(abs(c - 1.0) for c in closed),
        "why": "the supplied sums (0.9999) are outside the unchanged 1e-6 roundoff bound; the native pavement rescaling "
               "uses fine = 1 - gravel, so Fortran and SYRUP must read the SAME closed effective fractions",
        "not": "not the original unmodified input; the raw archive is untouched",
    }
    return out, record


def derived_constant_map(dem_header: list[str], token: str) -> bytes:
    return layout(dem_header, [token] * (NROWS * NCOLS))


# ----------------------------------------------------------------------------- XML
def xml_edits() -> list[tuple[str, str, str]]:
    edits = [("input_folder", '<input_folder value=".\\Input\\input_p1\\" />', f'<input_folder value="./Input/{CASE}/" />'),
             ("output_folder", '<output_folder value=".\\Output\\" />', '<output_folder value="./Output/" />'),
             ("finalInfiltrationRateDistribution", '<finalInfiltrationRateDistribution value="normal" />',
              '<finalInfiltrationRateDistribution value="deterministic" />')]
    for tag, old, new in (("dem", "p1dem.asc", DEM), ("rainfall_data", "p1_01_08_06.dat", RAIN),
                          ("rainfall-scaling_map", "rm_new.asc", RM), ("vegetation-cover_map", "p1vegcover.asc", VEG_ZERO),
                          ("pavement_map", "p1pavcoverveg.asc", PAVE), ("surface-type_map", "p1_surface_type.asc", STYPE),
                          ("final_infiltration_map", "p1ksat290806.asc", KSAT_REF),
                          ("initial_soil-moisture_map", "p1sm290905.asc", SM_REF),
                          ("saturated_soil-moisture_map", "thetasat39.asc", THETA)):
        edits.append((tag, f'<{tag} value="{old}" />', f'<{tag} value="{new}" />'))
    edits += [(f"particle_size_map/phi_{k}", f"<phi_{k}>plot1_phi1.asc</phi_{k}>", f"<phi_{k}>{EFFECTIVE_PHI[k - 1]}</phi_{k}>")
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
    for tag, value in {**P1.FIXED_SETTINGS, "friction_factor_type": "1", "use_final_infiltration_map": "false",
                       "use_initial_soil_moisture_map": "false", "use_saturated_soil_moisture_map": "true",
                       "use_suction_map": "false", "use_drainage_map": "false", "use_friction_factor_map": "false",
                       "number_of_surface_types": "1", "flow_direction": "4"}.items():
        _require(tree.find(tag) is not None and tree.find(tag).get("value") == value,
                 f"{tag} is not {value!r}; the audited standardized configuration changed")
    return out, applied


# ----------------------------------------------------------------------------- DAT inventory (never migrated)
def audit_abbott_dat(upstream: Path) -> dict:
    dat = P1.lf_normalize("dat", (upstream / CASE / "mahleran_input.dat").read_bytes()).decode("latin-1").splitlines()
    _require(dat[0].strip() == "Parameter specification for Mahleran Version 1.01.4", "unexpected DAT header")
    present = {p.name for p in (upstream / CASE).iterdir() if p.is_file()}
    resolved, numeric = [], []
    for i, line in enumerate(dat[1:], start=2):
        token = line.strip()
        if not token:
            continue
        try:
            P1._num(token.split()[0])
            is_name = False
        except ValueError:
            is_name = "#" not in token.split()[0]
        if is_name:  # a file/folder-name record; numeric records are inventoried raw, never interpreted
            stem = token.split()[0].rstrip("/")
            hits = sorted(n for n in present if n.lower() in (stem.lower(), stem.lower() + ".asc"))
            resolved.append({"line": i, "dat": token, "files": hits,
                             "resolution": "exact" if stem in hits or stem + ".asc" in hits else
                             ("case-insensitive unique" if len(hits) == 1 else "none")})
        else:
            numeric.append({"line": i, "dat": token})
    rain = [r for r in resolved if r["dat"].lower() == RAIN.lower()]
    _require(len(rain) == 1 and rain[0]["files"] == [RAIN], "DAT rainfall name does not resolve uniquely to 300700A.dat")
    return {"status": "inventory only; v1.01.4 reader unavailable; NO numeric DAT value is interpreted or migrated and "
                      "no calibration equivalence is claimed",
            "file_name_lines": resolved, "uninterpreted_numeric_lines": numeric,
            "known_differences_from_this_companion": [
                "DAT ff_type 3 (feedback/dynamic friction) with ffave rows 2/26/120/1.5: companion uses constant type-1 "
                "friction 21.45 (Plot1 XML)",
                "DAT 4-surface-type infiltration rows (ksave 0.01.., psiave 46.6.., drain 0.05.., soil_thick 0.30..): "
                "companion uses the Plot1 XML infiltration model 2 / type 2 constants",
                "DAT stormlength 1980 s and iroute 1: companion uses 5400 s (explicit common window) and method 5",
                "DAT raindrop a/b/c/hs/d rows and nutrient rows: companion uses the Plot1 XML coefficients",
                "DAT vegetation ab_veg_cal / cover ab_cover_cal: companion uses a declared zero-vegetation map"]}


# ----------------------------------------------------------------------------- driver
def plan(upstream: Path, manifest: Path, reference: Path) -> dict:
    listed = PC.verify_upstream(upstream, manifest, CASE)
    root_xml = (reference / "mahleran_input.xml").read_bytes()
    xml, edits = effective_xml(root_xml)

    def source(fname: str) -> tuple[bytes, dict]:
        _require(fname in listed, f"{fname} is not in the pinned upstream {CASE}")
        original = (upstream / CASE / fname).read_bytes()
        lf = P1.lf_normalize(fname, original)
        local = reference / "Input" / CASE / fname
        _require(local.is_file() and local.read_bytes() == lf, f"{fname}: LF-normalized upstream bytes differ from the "
                                                                "reference copy")
        return lf, {"repository": PC.UPSTREAM_REPOSITORY, "commit": P1.UPSTREAM_COMMIT, "path": f"{CASE}/{fname}",
                    "upstream_sha256": sha(original), "lf_sha256": sha(lf), "equals_reference_copy": True}

    files, records = {}, []
    parsed = {}
    for fname in (DEM, RM, PAVE, THETA, KSAT_REF, SM_REF, VEG_REPLACED, *RAW_PHI):
        lf, src = source(fname)
        parsed[fname] = parse_raster(fname, lf)
        parsed[fname] = (parsed[fname][0], parsed[fname][1], src)
    dem_header = parsed[DEM][0]
    nodata = _nodata(dem_header)
    for fname, (header, _tokens, _src) in parsed.items():
        _require([h.split() for h in header] == [h.split() for h in dem_header],
                 f"{fname}: header differs from the DEM's")
    rm_tokens = parsed[RM][1]
    interior = [0 < i // NCOLS < NROWS - 1 and 0 < i % NCOLS < NCOLS - 1 for i in range(NROWS * NCOLS)]
    active = [inside and float(t) != nodata for inside, t in zip(interior, rm_tokens)]
    _require(all(float(t) > 0.0 for t, a in zip(rm_tokens, active) if a), "an active rainfall weight is not positive")
    _require(all(float(t) != nodata for t in parsed[DEM][1]), "the DEM holds nodata; this companion admits no missing height")

    def add(fname, data, rec):
        _require(fname not in files, f"{fname} written twice")
        files[fname] = data
        records.append({"file": fname, "sha256": sha(data), **rec})

    for fname in (DEM, RM, PAVE, THETA, KSAT_REF, SM_REF):
        header, tokens, src = parsed[fname]
        data = layout(header, tokens)
        add(fname, data, {"origin": "upstream, CRLF->LF, row layout (tokens verbatim)", "source": src,
                          "active_in_v123": fname not in (KSAT_REF, SM_REF),
                          "tokens_verbatim": parse_raster(fname, data)[1] == tokens})
    closed, closure = close_grain_maps({n: parsed[n][:2] for n in RAW_PHI}, active)
    for raw, eff in zip(RAW_PHI, EFFECTIVE_PHI):
        add(eff, layout(parsed[raw][0], closed[raw]),
            {"origin": f"EFFECTIVE closed grain map from upstream {raw} (active cells divided by the six-map sum, %.17g; "
                       "row layout)", "source": parsed[raw][2]})
    add(VEG_ZERO, derived_constant_map(dem_header, "0"),
        {"origin": f"derived: DEM header, every cell 0 percent (replaces the DAT's {VEG_REPLACED})",
         "replaced_source": parsed[VEG_REPLACED][2]})
    add(STYPE, derived_constant_map(dem_header, "1"),
        {"origin": "derived: DEM header, every cell surface type 1 (one surface type, as the Plot1 XML)"})
    rain_lf, rain_src = source(RAIN)
    rain, rain_record = PC.normalize_rain(RAIN, (upstream / CASE / RAIN).read_bytes())
    _require(rain == rain_lf or rain == rain_lf + b"\n", "rainfall needed more than LF normalization")
    add(RAIN, rain, {"origin": "upstream, CRLF->LF (final newline added)", "source": rain_src, "rainfall": rain_record,
                     "dat_reference": "300700a.dat (lower case in the DAT) -> 300700A.dat (unique case-insensitive match)"})
    refs = P1.referenced_files(xml)
    _require(set(refs.values()) == set(files), f"XML references {sorted(set(refs.values()))} != staged {sorted(files)}")
    return {"xml": xml, "edits": edits, "files": files, "records": records, "grain_closure": closure,
            "active": {"n_active": sum(active), "n_inactive_interior": sum(interior) - sum(active),
                       "rule": "interior rainfall-scaling value != nodata"},
            "dat_audit": audit_abbott_dat(upstream)}


def prepare(output: Path, build_name: str = P1.DEFAULT_LEDGER_BUILD, upstream: Path = P1.DEFAULT_UPSTREAM,
            manifest: Path = P1.DEFAULT_MANIFEST, reference: Path = P1.DEFAULT_REFERENCE) -> dict:
    output, upstream, reference = output.resolve(), upstream.resolve(), reference.resolve()
    pin, info, source_root = P1.verify_current_build(build_name)  # historical/uncorrected builds refused before writing
    forbidden = [reference, upstream, *P1.CASE_TREES, pin["build"], source_root]
    _require(not output.exists(), f"output {output} exists; a NEW directory is required")
    _require(not any(output.is_relative_to(r.resolve()) or r.resolve().is_relative_to(output) for r in forbidden),
             "output overlaps a reference, input, case or build tree")
    reference_before = P1.inventory(reference)
    p = plan(upstream, manifest, reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        shutil.copytree(source_root / "src", stage / "src")
        shutil.copytree(source_root / "nbproject", stage / "nbproject")
        shutil.copy2(source_root / "Makefile", stage / "Makefile")
        bad = [n for n, h in info["source_sha256"].items() if sha(stage / n) != h]
        _require(not bad, f"copied sources differ from the build receipt: {bad[:5]}")
        (stage / "mahleran_input.xml").write_bytes(p["xml"])
        (stage / "Input" / CASE).mkdir(parents=True)
        for fname, data in p["files"].items():
            (stage / "Input" / CASE / fname).write_bytes(data)
        (stage / "Output").mkdir()
        _require(P1.inventory(reference) == reference_before, "reference tree changed during preparation")
        report = {
            "status": "prepared, no storm executed; independent review pending",
            "case": f"MAHLERAN_inputs/{CASE} {QUALIFICATION}", "qualification_scope": QUALIFICATION,
            "reference_root": str(reference), "copy_root": str(output),
            "original_sha256": reference_before, "prepared_sha256": P1.inventory(stage),
            "case_input_sha256": {f"Input/{CASE}/{n}": sha(stage / "Input" / CASE / n) for n in sorted(p["files"])},
            "upstream": {"repository": PC.UPSTREAM_REPOSITORY, "commit": P1.UPSTREAM_COMMIT, "case": CASE,
                         "manifest": str(manifest), "manifest_sha256": P1.MANIFEST_SHA256},
            "root_xml_sha256": P1.ROOT_XML_SHA256, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
            "inputs": p["records"], "grain_closure": p["grain_closure"], "active_mask": p["active"],
            "standardized_from_plot1_xml": ["infiltration (model 2, type 2, deterministic ksat, suction 46.6 mm, "
                                            "drainage 0.05, theta0 0.25, soil 0.3 m)",
                                            "friction type 1 constant 21.45 (no dynamic friction)",
                                            "raindrop a/b/c/d/max, density 2.65, active_layer_sensitivity, KE 2",
                                            "stormlength 5400 s (explicit common window; rain ends at 2220 s), dt 1 s, "
                                            "routing method 5, D4, update_topography=n", "one surface type (derived map)"],
            "build": P1.current_build_record(build_name, pin, info, source_root,
                                             source_change="inherited: dry-cell raindrop detachment/splash disabled; "
                                                           "wet branch unchanged; local rain index corrected "
                                                           "(infilt.for:71)"),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (declared derived map)", "pavement": "retained (Abbott map)",
                                 "direct_dry_splash": "disabled (inherited build)", "rain_assisted_wet_detachment": "enabled",
                                 "grain_maps": "six EFFECTIVE closed maps from Abbott's supplied maps"},
            "dat_audit": p["dat_audit"],
            "limits": ["run_mahleran.py inventories Input/input_p1 only; run prepare_abbott.py --check before and after",
                       "legacy replay in SYRUP is unlimited-supply fixed-composition, not finite-bed qualification",
                       "Abbott DAT calibration unrepresented; 5400 s is a common window, not a flow-complete claim"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def check_prepared(prepared: Path) -> dict:
    """The existing companion check (inventory, case inputs, XML) plus this case's identity and build source pins."""
    out = PC.check_prepared(prepared)
    m = json.loads((prepared / "benchmark_manifest.json").read_text())
    _require(m["upstream"]["case"] == CASE, "prepared tree is not the Abbott companion")
    pin, info, _ = P1.verify_build(m["build"]["name"])
    _require(pin["executable_sha256"] == m["build"]["executable_sha256"], "build pin differs from the manifest")
    bad = [n for n, h in info["source_sha256"].items() if sha(prepared / n) != h]
    _require(not bad and len(info["source_sha256"]) == m["build"]["n_sources"], f"prepared build sources differ: {bad[:5]}")
    return {**out, "n_build_sources_verified": len(info["source_sha256"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, help="NEW prepared MAHLERAN tree")
    ap.add_argument("--build", choices=sorted(P1.BUILDS), default=P1.DEFAULT_LEDGER_BUILD,
                    help=f"corrected build for the NEW tree (admitted: {sorted(P1.CURRENT_BUILDS)}; historical names "
                         "are recognized only to be refused before anything is written)")
    ap.add_argument("--upstream-root", type=Path, default=P1.DEFAULT_UPSTREAM)
    ap.add_argument("--manifest", type=Path, default=P1.DEFAULT_MANIFEST)
    ap.add_argument("--reference", type=Path, default=P1.DEFAULT_REFERENCE)
    ap.add_argument("--audit-only", action="store_true", help="verify and print the audit; write nothing")
    ap.add_argument("--check", type=Path, help="re-verify an existing prepared companion; write nothing")
    args = ap.parse_args(argv)
    try:
        if args.check:
            out = check_prepared(args.check.resolve())
        elif args.audit_only:
            p = plan(args.upstream_root.resolve(), args.manifest, args.reference.resolve())
            out = {"qualification_scope": QUALIFICATION, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
                   "inputs": p["records"], "grain_closure": p["grain_closure"], "active_mask": p["active"],
                   "dat_audit": p["dat_audit"]}
        else:
            _require(args.output is not None, "--output is required")
            r = prepare(args.output, args.build, args.upstream_root, args.manifest, args.reference)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build")}
    except PrepareError as exc:
        print(f"prepare_abbott refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
