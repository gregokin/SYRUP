"""Prepare, but do not run, the matched RFID_2014 companion of upstream MAHLERAN_inputs (case folder RFID_2014).

Source: the VALID `RFID_2014/mahleran_input.xml` (v1.2.0) of the pinned MAHLERAN_inputs revision; the malformed
`mahleran_input (2).xml` is never used (recorded). Every input is the upstream file after CRLF->LF only, verified equal to
the local MAHLERAN reference copy, except the declared items below. Effective top-level `mahleran_input.xml` edits (exact,
unique text replacements on the LF source; anything else refused):

  input/output folders -> POSIX (`./Input/RFID_2014/`, `./Output/`);
  use_drainage_map false -> true, drainage-map_map "" -> `rfid_2014_drainage_const.asc` (DERIVED constant map holding the
      XML drainage_parameter_mean type_1 (0.05) on every cell, written with the DEM's six header lines verbatim). The native
      setup with inf_type != 2 and no drainage map overwrites psi with the drainage mean and leaves drain_par 0
      (MAHLERAN_storm_setting_xml.f90 524-529); with the map, lines 518-522 read drain_par and psi keeps the XML suction
      (lines 475-484). No physics code changes;
  rainfall-scaling_map -> `rfid_2014_scaling_ring_nodata.asc` (DERIVED: every exterior-ring value != nodata set to the
      nodata marker; every interior token byte-identical), so the native outlet accounting (rmask < 0 receivers) matches
      the existing SYRUP RFID export policy (every ring cell is an export receiver). Active rainfall weights unchanged;
  flow-routing_solution_method 2 -> 5 (matches SYRUP method 5; native method 2 is historical only);
  sediment-routing_solution_method value 2 INSERTED (absent from the v1.2.0 XML; the native code stops on any value other
      than 1 or 2, route_sediment_xml.f90 301-310; 2 = Crank-Nicolson, the root v1.2.3 / SYRUP legacy replay choice).

Unchanged and verified: event runtype, update_topography n, infiltration model 1 / parameter type 1, one surface type,
friction type 1, rain_type 2, dt 1 s, KE 2, use_map_phi, suction 23.6, drainage 0.05, soil 0.21, grains, terrain, rain.
Vegetation: the source map is ALREADY 0 on every non-nodata cell (verified; no derived map). calib.dat (read natively when
present: ksat_mod = psi_mod = 1.0) is staged. The original source XML is preserved (LF) as an unused input file.
Elevation/routing fixed, no ET/vegetation dynamics (event mode), no direct dry splash (inherited no-splash build).
Build: since 2026-10-28 only the corrected capture build (`capture_local_rain`, infilt.for:71 `r2(i, j)`) is admitted
for preparation; `capture_7i` is a read-only historical identity (RFID's infiltration model 1 bypasses the corrected
branch, but every new native run uses the corrected source regardless).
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
import prepare_companion as PC  # noqa: E402  (accepted: upstream verification, rain normalization, check_prepared)
import prepare_p1 as P1  # noqa: E402  (accepted: pins, builds, LF helper, XML flatten, inventory)
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

CASE = "RFID_2014"
SOURCE_XML = "mahleran_input.xml"
MALFORMED_XML = "mahleran_input (2).xml"
DRAINAGE_MAP = "rfid_2014_drainage_const.asc"
SCALING_SOURCE = "rfid_2014_scaling.asc"
SCALING_MAP = "rfid_2014_scaling_ring_nodata.asc"
VEGETATION_MAP = "rfid_2014_veg.asc"
PRESERVED_XML = "source_mahleran_input_unused.xml"
NODATA_TOKEN = "-9999"
QUALIFICATION = ("matched RFID_2014 companion: actual RFID terrain, rain, grains, pavement, moisture and K setup (native "
                 "inf_type 1) with the INTENDED XML suction/drainage via a declared constant drainage map, routing method 5, "
                 "sediment routing 2, ring rmask nodata; not the historical native method-2/drainage-bug run")
FIXED = {"version": "1.2.0", "runtype": "event", "update_topography": "n", "infiltration_model": "1",
         "infiltration-parameter_type": "1", "number_of_surface_types": "1", "friction_factor_type": "1",
         "rain_type": "2", "time_step": "1.0", "KE_model_type": "2", "use_map_phi": "true", "use_suction_map": "false",
         "use_final_infiltration_map": "false", "flow-routing_solution_method": "5",
         "sediment-routing_solution_method": "2", "use_drainage_map": "true", "drainage-map_map": DRAINAGE_MAP}
TYPE1 = {"wetting_front_suction_mean": "23.6", "drainage_parameter_mean": "0.05", "soil_thickness": "0.21"}
EDITS = (
    ("input_folder", '<input_folder value=".\\Input\\RFID_2014\\" />', '<input_folder value="./Input/RFID_2014/" />'),
    ("output_folder", '<output_folder value=".\\Output\\RFID_2014\\" />', '<output_folder value="./Output/" />'),
    ("rainfall-scaling_map", f'<rainfall-scaling_map value="{SCALING_SOURCE}" />',
     f'<rainfall-scaling_map value="{SCALING_MAP}" />'),
    ("drainage-map_map", '<drainage-map_map value="" />', f'<drainage-map_map value="{DRAINAGE_MAP}" />'),
    ("use_drainage_map", '<use_drainage_map value="false" />', '<use_drainage_map value="true" />'),
    ("flow-routing_solution_method", '<flow-routing_solution_method value="2" />',
     '<flow-routing_solution_method value="5" />\n  <sediment-routing_solution_method value="2" />'),
)


def _grid_layout(name: str, data: bytes) -> tuple[list[str], int, int, list[str]]:
    """Header lines (verbatim) and body tokens of a legacy ESRI grid; strict counts (same rule as rfid_case reader)."""
    lines = data.decode("ascii").split("\n")
    header = lines[:6]
    keys = [h.split()[0].lower() for h in header]
    _require(keys == ["ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"],
             f"{name}: header keys {keys} are not the native fixed order")
    ncols, nrows = int(header[0].split()[1]), int(header[1].split()[1])
    tokens = " ".join(lines[6:]).split()
    _require(len(tokens) == nrows * ncols, f"{name}: {len(tokens)} body values, header declares {nrows} x {ncols}")
    for t in tokens:
        float(t)
    return header, nrows, ncols, tokens


def ring_nodata_scaling(source_lf: bytes) -> tuple[bytes, dict]:
    """Every exterior-ring token whose value differs from the nodata marker becomes the marker; interior tokens are kept
    byte-identical; the one-value-per-line layout of the source is kept."""
    header, nrows, ncols, tokens = _grid_layout(SCALING_SOURCE, source_lf)
    _require(float(header[5].split()[1]) == -9999.0, "scaling map nodata is not -9999")
    out, changed = list(tokens), []
    for idx, tok in enumerate(tokens):
        r, c = divmod(idx, ncols)
        if (r in (0, nrows - 1) or c in (0, ncols - 1)) and float(tok) != -9999.0:
            out[idx] = NODATA_TOKEN
            changed.append({"row_north_first_0based": r, "col_0based": c, "source_value": tok})
    interior_same = all(out[i] == tokens[i] for i in range(len(tokens))
                        if not (divmod(i, ncols)[0] in (0, nrows - 1) or divmod(i, ncols)[1] in (0, ncols - 1)))
    _require(interior_same, "internal error: an interior scaling token changed")
    data = ("\n".join(header + out) + "\n").encode("ascii")
    values = sorted({c["source_value"] for c in changed})
    return data, {"n_ring_cells": 2 * ncols + 2 * (nrows - 2), "n_ring_cells_changed_to_nodata": len(changed),
                  "source_ring_values_changed": values, "changed_cells": changed,
                  "interior_tokens_byte_identical": True}


def constant_drainage_map(dem_lf: bytes, value_token: str) -> bytes:
    header, nrows, ncols, _ = _grid_layout("DEM", dem_lf)
    return ("\n".join(header + [value_token] * (nrows * ncols)) + "\n").encode("ascii")


def effective_xml(source_lf: bytes) -> tuple[bytes, list[dict]]:
    text, applied = source_lf.decode("utf-8"), []
    try:
        ET.fromstring(source_lf)  # well-formed (the malformed variant is never used)
    except ET.ParseError as exc:
        raise PrepareError(f"source XML is malformed ({exc}); refusing") from None
    for label, old, new in EDITS:
        _require(text.count(old) == 1, f"expected exactly one {old!r} in the RFID source XML")
        text = text.replace(old, new)
        applied.append({"element": label, "from": old, "to": new})
    out = text.encode("utf-8")
    before, after = P1._flatten(source_lf), P1._flatten(out)
    _require(set(after) - set(before) == {"/sediment-routing_solution_method#1"} and set(before) <= set(after),
             "unexpected XML element structure change")
    changed = sorted(k for k in before if before[k] != after[k])
    _require(changed == sorted("/" + e + "#1" for e in ("input_folder", "output_folder", "rainfall-scaling_map",
                                                         "drainage-map_map", "use_drainage_map",
                                                         "flow-routing_solution_method")),
             f"XML edits touched {changed}")
    tree = ET.fromstring(out)
    for tag, want in FIXED.items():
        _require(tree.find(tag) is not None and tree.find(tag).get("value") == want, f"{tag} is not {want!r}")
    for tag, want in TYPE1.items():
        _require(tree.find(tag) is not None and (tree.find(tag).find("type_1").text or "").strip() == want,
                 f"{tag} type_1 is not {want}")
    return out, applied


def plan(upstream: Path, manifest: Path, reference: Path) -> dict:
    listed = PC.verify_upstream(upstream, manifest, CASE)
    _require(MALFORMED_XML in listed, "the pinned upstream revision changed its RFID XML set")
    src = upstream / CASE
    local = reference / "Input" / CASE

    def lf(name: str) -> bytes:
        data = P1.lf_normalize(name, (src / name).read_bytes())
        _require((local / name).is_file() and (local / name).read_bytes() == data,
                 f"{name}: LF-normalized upstream bytes differ from the local reference copy")
        return data

    source_xml = lf(SOURCE_XML)
    xml, edits = effective_xml(source_xml)
    tree = ET.fromstring(xml)
    drainage_token = (tree.find("drainage_parameter_mean").find("type_1").text or "").strip()
    refs = P1.referenced_files(xml)
    files, records = {}, []

    def source_record(name: str) -> dict:
        return {"repository": PC.UPSTREAM_REPOSITORY, "commit": P1.UPSTREAM_COMMIT, "path": f"{CASE}/{name}",
                "sha256": listed[name]["sha256"]}

    dem = lf(refs["dem"])
    for key, name in sorted(refs.items()):
        if name == DRAINAGE_MAP:
            data = constant_drainage_map(dem, drainage_token)
            rec = {"origin": f"derived: constant XML drainage_parameter_mean type_1 ({drainage_token}) on every cell, "
                             f"DEM header lines verbatim", "derived_from": source_record(refs["dem"])}
        elif name == SCALING_MAP:
            data, ring = ring_nodata_scaling(lf(SCALING_SOURCE))
            rec = {"origin": "derived: exterior-ring values -> nodata (-9999); interior byte-identical",
                   "derived_from": source_record(SCALING_SOURCE), "ring_control": ring}
        elif name == refs["rainfall_data"]:
            original = (src / name).read_bytes()
            lf(name)
            data, rain = PC.normalize_rain(name, original)
            rec = {"origin": "upstream, CRLF->LF + native-format check", "source": source_record(name), "rainfall": rain}
        else:
            data = lf(name)
            rec = {"origin": "upstream, CRLF->LF", "source": source_record(name), "equals_reference_copy": True}
            if name.endswith(".asc"):
                _grid_layout(name, data)
        rec.update(xml_key=key, file=name, sha256=sha(data))
        _require(name not in files or files[name] == data, f"{name} referenced with different content")
        files[name] = data
        records.append(rec)
    veg = [float(t) for t in _grid_layout(VEGETATION_MAP, files[refs["vegetation-cover_map"]])[3]]
    _require(refs["vegetation-cover_map"] == VEGETATION_MAP and all(v in (0.0, -9999.0) for v in veg),
             "RFID vegetation map is not 0 on every non-nodata cell")
    files["calib.dat"] = lf("calib.dat")
    records.append({"xml_key": None, "file": "calib.dat", "origin": "upstream, CRLF->LF (read natively when present: "
                    "ksat_mod, psi_mod)", "source": source_record("calib.dat"), "sha256": sha(files["calib.dat"])})
    files[PRESERVED_XML] = source_xml
    records.append({"xml_key": None, "file": PRESERVED_XML, "origin": "original valid source XML, CRLF->LF, preserved "
                    "UNUSED (the application reads the top-level effective XML)", "source": source_record(SOURCE_XML),
                    "sha256": sha(source_xml)})
    return {"xml": xml, "edits": edits, "files": files, "records": records,
            "vegetation_check": "source vegetation map is 0 on every non-nodata cell; no derived map",
            "excluded": {MALFORMED_XML: "malformed XML (unquoted phi attribute, line 79); never used",
                         "other_unreferenced_files": sorted(set(listed) - set(files) - {SOURCE_XML, MALFORMED_XML})}}


def prepare(output: Path, build_name: str = P1.DEFAULT_CAPTURE_BUILD, upstream: Path = P1.DEFAULT_UPSTREAM,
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
        for name, data in p["files"].items():
            (stage / "Input" / CASE / name).write_bytes(data)
        (stage / "Output").mkdir()
        _require(P1.inventory(reference) == reference_before, "reference tree changed during preparation")
        report = {
            "status": "prepared, no storm executed; independent review pending",
            "case": f"MAHLERAN_inputs/{CASE} {QUALIFICATION}", "qualification_scope": QUALIFICATION,
            "reference_root": str(reference), "copy_root": str(output),
            "original_sha256": reference_before, "prepared_sha256": P1.inventory(stage),
            "case_input_sha256": {f"Input/{CASE}/{n}": sha(stage / "Input" / CASE / n) for n in sorted(p["files"])},
            "upstream": {"repository": PC.UPSTREAM_REPOSITORY, "commit": P1.UPSTREAM_COMMIT, "case": CASE,
                         "manifest": str(manifest), "manifest_sha256": P1.MANIFEST_SHA256,
                         "source_xml": f"{CASE}/{SOURCE_XML}"},
            "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"], "inputs": p["records"],
            "vegetation_check": p["vegetation_check"], "excluded": p["excluded"],
            "transforms": ["CRLF->LF on every staged upstream text file (verified equal to the local reference copies)",
                           f"derived {DRAINAGE_MAP}", f"derived {SCALING_MAP} (ring control)",
                           "effective XML edits listed in xml_edits"],
            "historical_native_configuration": {"flow_routing_solution_method": 2,
                                                "sediment_routing": "absent (an earlier root diagnostic added 1)",
                                                "drainage": "native setup bug: psi overwritten by 0.05, drain_par 0"},
            "build": P1.current_build_record(build_name, pin, info, source_root),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (source map verified)", "direct_dry_splash": "disabled",
                                 "rain_assisted_wet_detachment": "enabled"},
            "limits": ["run_mahleran.py inventories Input/input_p1 only: check this tree with prepare_companion.py --check "
                       "before and after each run", "native method 5 has not previously been executed on RFID's masked "
                       "nodata interior; the run itself qualifies it"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, help="NEW prepared MAHLERAN tree")
    ap.add_argument("--build", choices=sorted(P1.BUILDS), default=P1.DEFAULT_CAPTURE_BUILD,
                    help=f"corrected build for the NEW tree (admitted: {sorted(P1.CURRENT_BUILDS)}; historical names "
                         "are recognized only to be refused before anything is written)")
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.audit_only:
            p = plan(P1.DEFAULT_UPSTREAM, P1.DEFAULT_MANIFEST, P1.DEFAULT_REFERENCE)
            out = {"effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"], "inputs": p["records"],
                   "excluded": p["excluded"]}
        else:
            _require(args.output is not None, "--output is required")
            r = prepare(args.output, args.build)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build")}
    except PrepareError as exc:
        print(f"prepare_rfid refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
