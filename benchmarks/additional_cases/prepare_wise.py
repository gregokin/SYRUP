"""Prepare, but do not run, the STANDARDIZED modern-XML companion of upstream MAHLERAN_inputs Test3_Wise_110801 with
the USER-SELECTED common valid-data mask (2026-10-28: "treat the cells with Xs the same as the white cells, and run the
same surface on mahleran and syrup").

Qualification scope: Wise's actual TERRAIN (wisedem2.asc, every value token unchanged, nodata kept), the SELECTED joint
valid-data mask (wrm04022_joint_valid.asc, bytes unchanged: the original wrm04022 weights with the ten active cells that
have no DEM height made inactive), PAVEMENT, SATURATED MOISTURE, SIX GRAIN MAPS and RAINFALL EVENT (110801W.dat), with
the audited Plot1 (Laurap1, v1.2.3) hydrology / friction / sediment coefficients exactly as the other companions. NOT
the Wise v1.01.4 DAT calibration (inventoried only, never migrated) and NOT an original-input acceptance: this is the
corrected-input (selected-mask) variant, shared by Fortran and SYRUP.

Edits to the pinned root mahleran_input.xml (anything else refused): POSIX folders (input ./Input/Test3_Wise_110801/);
finalInfiltrationRateDistribution deterministic; dem wisedem2.asc, rainfall 110801W.dat, rainfall-scaling the selected
mask, pavement wise_pave_cal.asc, saturated moisture wisethetasat.asc, phi_1..6 the EFFECTIVE closed maps; derived
zero-vegetation and surface-type-1 maps; final_infiltration_map / initial_soil-moisture_map -> Wise's supplied maps
(referenced only, inactive). Unchanged: event runtype, update_topography=n, routing method 5, constant friction type 1,
dt 1 s, KE 2, every coefficient, stormlength 5400 s (an explicit COMMON window, not a flow-complete claim).

Effective-input transformations (declared, recorded, shared; the source archive and the selected mask are untouched):
  * CRLF -> LF; every upstream file used equals the local MAHLERAN reference copy after LF normalization;
  * row layout (59 records of 24 tokens; header records and value tokens verbatim) for the one-value-per-line rasters;
  * NoData MARKERS of the property maps (pavement, theta_sat, six grains): the supplied '-9999.999' (which is not the
    header's -9999) becomes '-9999'; no valid value is touched;
  * the TEN cells the selected mask makes inactive get the '-9999' marker in those property maps (their valid source
    values are recorded) so the inactive set is the same in every map (the masked policy's strict alignment);
  * GRAIN CLOSURE exactly as the Abbott companion: the supplied six fractions sum to 0.9999 on the 1185 active cells;
    each is divided by the cell's sum and written %.17g (the 1e-6 roundoff bound is unchanged);
  * rainfall: CRLF -> LF and the trailing blank of the start-time record removed (native fixed columns preserved).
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
import prepare_companion as PC  # noqa: E402  (upstream pin, native rain format, companion check)
import prepare_p1 as P1  # noqa: E402  (pins, builds, LF, XML flatten)
from prepare_p1 import PrepareError, _require, sha  # noqa: E402

CASE = "Test3_Wise_110801"
NROWS, NCOLS, CELLSIZE = 59, 24, 0.5
MARKER = "-9999"
DEM, PAVE, THETA, RAIN = "wisedem2.asc", "wise_pave_cal.asc", "wisethetasat.asc", "110801W.dat"
ORIGINAL_MASK = "wrm04022.asc"
KSAT_REF, SM_REF = "wise_inf_10_110801.asc", "wisesm110801.asc"  # referenced, inactive (use_* false)
RAW_PHI = tuple(f"wise_phi{k}.asc" for k in range(1, 7))
EFFECTIVE_PHI = tuple(f"wise_phi{k}_closed.asc" for k in range(1, 7))
VEG_ZERO, STYPE = "wise_vegetation_zero.asc", "wise_surface_type_1.asc"
VEG_REPLACED = "wvg04022.asc"
SELECTION_DIR = P1.SYRUP_ROOT / "cases/mahleran_inputs/proposals/wise_joint_valid_mask"
MASK = "wrm04022_joint_valid.asc"
MASK_SHA256 = "e90cacb2d850aaa4772b82fa1c4eb87ca36a1ae74320751ab99a4bd791997830"
SOURCE_DEM_SHA256 = "6545a204d9abf8755759ec72cebd875cdad74430790212e1257f4ce171371cf4"
SOURCE_MASK_SHA256 = "934f32e02f69f29cb0cb38a756c1588ea943999f91d1e3224ed98c01d505fe55"
EXPECTED = {"n_active": 1185, "n_inactive_interior": 69, "n_newly_inactive": 10, "dem_nodata_total": 96,
            "dem_nodata_interior": 58}
QUALIFICATION = ("standardized modern-XML companion, USER-SELECTED common valid-data mask (corrected-input variant): "
                 "Wise terrain, selected mask, rainfall, closed grain maps, pavement and theta_sat with Plot1 (Laurap1) "
                 "hydrology/friction/sediment coefficients; Wise DAT calibration NOT represented; not an "
                 "original-input acceptance")


# ----------------------------------------------------------------------------- rasters
def parse_raster(name: str, data: bytes) -> tuple[list[str], list[str]]:
    lines = data.decode("ascii").split("\n")
    header = lines[:6]
    keys = [h.split()[0].lower() for h in header if h.split()]
    _require(keys == ["ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"],
             f"{name}: unexpected header keys {keys}")
    ncols, nrows = int(header[0].split()[1]), int(header[1].split()[1])
    _require((nrows, ncols, float(header[4].split()[1])) == (NROWS, NCOLS, CELLSIZE),
             f"{name}: grid {nrows} x {ncols} is not Wise's 59 x 24 @ 0.5 m")
    tokens = " ".join(lines[6:]).split()
    _require(len(tokens) == nrows * ncols, f"{name}: {len(tokens)} values, header declares {nrows * ncols}")
    for t in tokens:
        float(t)
    return header, tokens


def layout(header: list[str], tokens: list[str]) -> bytes:
    rows = [" ".join(tokens[i * NCOLS:(i + 1) * NCOLS]) for i in range(NROWS)]
    return ("\n".join(header + rows) + "\n").encode("ascii")


def _interior(i: int) -> bool:
    return 0 < i // NCOLS < NROWS - 1 and 0 < i % NCOLS < NCOLS - 1


def _missing(token: str) -> bool:
    """A recognized missing-value marker: the header's -9999 or the supplied -9999.999 (both < -9998)."""
    return float(token) <= -9998.0


def mask_properties(name: str, tokens: list[str], active: list[bool]) -> tuple[list[str], dict]:
    """Marker normalization (-9999.999 -> -9999) and the selected mask's newly inactive cells -> -9999."""
    out, markers, excluded = [], 0, []
    for i, t in enumerate(tokens):
        if _missing(t):
            markers += t != MARKER
            out.append(MARKER)
        elif _interior(i) and not active[i]:
            excluded.append({"north_first_0based": [i // NCOLS, i % NCOLS], "source_token": t})
            out.append(MARKER)
        else:
            out.append(t)
    return out, {"map": name, "markers_normalized_to_-9999": markers, "valid_cells_made_inactive": excluded,
                 "valid_tokens_changed_elsewhere": 0}


def close_grain_maps(effective: dict[str, list[str]], active: list[bool]) -> tuple[dict, dict]:
    """Same rule as prepare_abbott.close_grain_maps (active cells only, phi_k / six-map sum, %.17g)."""
    out = {n: list(effective[n]) for n in RAW_PHI}
    sums, changed = [], {n: 0 for n in RAW_PHI}
    for i, act in enumerate(active):
        if not act:
            continue
        cell = [float(effective[n][i]) for n in RAW_PHI]
        _require(all(0.0 <= v <= 1.0 for v in cell), f"active cell {i}: a grain fraction is nodata or outside [0, 1]")
        s = sum(cell)
        _require(abs(s - 1.0) <= 1.0e-3, f"active cell {i}: six-class sum {s} is not a four-decimal closure")
        sums.append(s)
        for n, v in zip(RAW_PHI, cell):
            new = format(v / s, ".17g")
            changed[n] += new != effective[n][i]
            out[n][i] = new
    closed = [sum(float(out[n][i]) for n in RAW_PHI) for i, a in enumerate(active) if a]
    return out, {"rule": "active cells only: phi_k / sum(phi_1..phi_6), written %.17g (same as Abbott)",
                 "raw_sum_unique": sorted({round(s, 12) for s in sums}), "factor_unique": sorted({1.0 / s for s in sums}),
                 "n_active_cells": len(sums), "changed_tokens_by_map": changed,
                 "effective_sum_max_abs_deviation_fp64": max(abs(c - 1.0) for c in closed),
                 "not": "not the original unmodified input; the raw archive is untouched"}


def derived_constant_map(dem_header: list[str], token: str) -> bytes:
    return layout(dem_header, [token] * (NROWS * NCOLS))


# ----------------------------------------------------------------------------- selected mask
def verify_selection(upstream: Path, selection_dir: Path = SELECTION_DIR) -> tuple[bytes, dict]:
    proposal = json.loads((selection_dir / "proposal.json").read_text())
    _require(str(proposal.get("status", "")).startswith("SELECTED"), "the Wise joint-mask proposal is not SELECTED")
    data = (selection_dir / MASK).read_bytes()
    _require(sha(data) == MASK_SHA256 == proposal["proposal_mask_sha256"], "selected mask bytes differ from the pin")
    _require(sha((upstream / CASE / DEM).read_bytes()) == SOURCE_DEM_SHA256 == proposal["source_dem_sha256"],
             "upstream DEM is not the proposal's source DEM")
    _require(sha((upstream / CASE / ORIGINAL_MASK).read_bytes()) == SOURCE_MASK_SHA256 == proposal["source_mask_sha256"],
             "upstream rainfall-scaling map is not the proposal's source mask")
    return data, {"file": MASK, "sha256": MASK_SHA256, "path": str(selection_dir / MASK), "status": proposal["status"],
                  "authorization": proposal.get("authorization"), "selection_utc": proposal.get("selection_utc"),
                  "cells_made_inactive_north_first_0based": proposal.get("cells_north_first_0based"),
                  "proposal_json_sha256": sha(selection_dir / "proposal.json")}


# ----------------------------------------------------------------------------- XML
def xml_edits() -> list[tuple[str, str, str]]:
    edits = [("input_folder", '<input_folder value=".\\Input\\input_p1\\" />', f'<input_folder value="./Input/{CASE}/" />'),
             ("output_folder", '<output_folder value=".\\Output\\" />', '<output_folder value="./Output/" />'),
             ("finalInfiltrationRateDistribution", '<finalInfiltrationRateDistribution value="normal" />',
              '<finalInfiltrationRateDistribution value="deterministic" />')]
    for tag, old, new in (("dem", "p1dem.asc", DEM), ("rainfall_data", "p1_01_08_06.dat", RAIN),
                          ("rainfall-scaling_map", "rm_new.asc", MASK), ("vegetation-cover_map", "p1vegcover.asc", VEG_ZERO),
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


def audit_wise_dat(upstream: Path) -> dict:
    """Inventory only (as prepare_abbott.audit_abbott_dat): map-name lines resolved to files, numeric lines raw."""
    dat = P1.lf_normalize("dat", (upstream / CASE / "mahleran_input.dat").read_bytes()).decode("latin-1").splitlines()
    _require(dat[0].strip() == "Parameter specification for Mahleran Version 1.01.4", "unexpected DAT header")
    present = {p.name for p in (upstream / CASE).iterdir() if p.is_file()}
    names, numeric = [], []
    for i, line in enumerate(dat[1:], start=2):
        token = line.strip()
        if not token:
            continue
        try:
            P1._num(token.split()[0])
            is_name = False
        except ValueError:
            is_name = "#" not in token.split()[0]
        if is_name:
            stem = token.split()[0].rstrip("/")
            hits = sorted(n for n in present if n.lower() in (stem.lower(), stem.lower() + ".asc"))
            names.append({"line": i, "dat": token, "files": hits,
                          "resolution": "exact" if stem in hits or stem + ".asc" in hits else
                          ("case-insensitive unique" if len(hits) == 1 else "none")})
        else:
            numeric.append({"line": i, "dat": token})
    rain = [r for r in names if r["dat"].lower() == RAIN.lower()]
    _require(len(rain) == 1 and rain[0]["files"] == [RAIN], "DAT rainfall name does not resolve uniquely to 110801W.dat")
    return {"status": "inventory only; v1.01.4 reader unavailable; NO numeric DAT value is interpreted or migrated and "
                      "no calibration equivalence is claimed",
            "file_name_lines": names, "uninterpreted_numeric_lines": numeric}


# ----------------------------------------------------------------------------- driver
def plan(upstream: Path, manifest: Path, reference: Path, selection_dir: Path = SELECTION_DIR) -> dict:
    listed = PC.verify_upstream(upstream, manifest, CASE)
    mask_bytes, selection = verify_selection(upstream, selection_dir)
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

    parsed = {}
    for fname in (DEM, ORIGINAL_MASK, PAVE, THETA, KSAT_REF, SM_REF, VEG_REPLACED, *RAW_PHI):
        lf, src = source(fname)
        header, tokens = parse_raster(fname, lf)
        parsed[fname] = (header, tokens, src)
    mask_header, mask_tokens = parse_raster(MASK, mask_bytes)
    dem_header = parsed[DEM][0]
    for fname, (header, _t, _s) in [*parsed.items(), (MASK, (mask_header, None, None))]:
        _require([h.split() for h in header] == [h.split() for h in dem_header], f"{fname}: header differs from the DEM's")
    nodata = float(dem_header[5].split()[1])
    _require(nodata == float(MARKER), "DEM header nodata is not -9999")
    active = [_interior(i) and not _missing(t) for i, t in enumerate(mask_tokens)]
    original_active = [_interior(i) and not _missing(t) for i, t in enumerate(parsed[ORIGINAL_MASK][1])]
    dem = parsed[DEM][1]
    newly = [i for i in range(NROWS * NCOLS) if original_active[i] and not active[i]]
    counts = {"n_active": sum(active), "n_inactive_interior": sum(map(_interior, range(NROWS * NCOLS))) - sum(active),
              "n_newly_inactive": len(newly), "dem_nodata_total": sum(_missing(t) for t in dem),
              "dem_nodata_interior": sum(_missing(t) and _interior(i) for i, t in enumerate(dem))}
    _require(counts == EXPECTED, f"selected-mask census {counts} differs from the selection {EXPECTED}")
    _require(not any(a and not o for a, o in zip(active, original_active)), "the selected mask activates a new cell")
    _require(all(_missing(dem[i]) for i in newly), "a newly inactive cell has a DEM height")
    _require(not any(a and _missing(t) for a, t in zip(active, dem)), "an ACTIVE cell has no DEM height")
    _require(all(float(mask_tokens[i]) == float(parsed[ORIGINAL_MASK][1][i]) for i in range(NROWS * NCOLS) if active[i]),
             "an active rainfall weight differs from the original map")
    _require(newly == sorted(r * NCOLS + c for r, c in selection["cells_made_inactive_north_first_0based"]),
             "newly inactive cells differ from the selection record")

    files, records = {}, []

    def add(fname, data, rec):
        _require(fname not in files, f"{fname} written twice")
        files[fname] = data
        records.append({"file": fname, "sha256": sha(data), **rec})

    add(DEM, layout(dem_header, dem), {"origin": "upstream, CRLF->LF, row layout; EVERY token verbatim (no fill)",
                                       "source": parsed[DEM][2], "tokens_verbatim": True})
    add(MASK, mask_bytes, {"origin": "USER-SELECTED joint valid-data mask, bytes unchanged", "source": selection})
    for fname in (KSAT_REF, SM_REF):
        header, tokens, src = parsed[fname]
        add(fname, layout(header, tokens), {"origin": "upstream, CRLF->LF, row layout (tokens verbatim); referenced "
                                                      "only, inactive in v1.2.3", "source": src, "active_in_v123": False})
    marker_records, effective = [], {}
    for fname in (PAVE, THETA, *RAW_PHI):
        header, tokens, src = parsed[fname]
        effective[fname], rec = mask_properties(fname, tokens, active)
        _require(len(rec["valid_cells_made_inactive"]) == len(newly), f"{fname}: excluded cells differ from the selection")
        marker_records.append(rec)
    for fname in (PAVE, THETA):
        add(fname, layout(parsed[fname][0], effective[fname]),
            {"origin": "upstream, CRLF->LF, row layout; markers -> -9999 and the selection's newly inactive cells -> "
                       "-9999 (recorded in nodata_transform)", "source": parsed[fname][2]})
    closed, closure = close_grain_maps(effective, active)
    for raw, eff in zip(RAW_PHI, EFFECTIVE_PHI):
        add(eff, layout(parsed[raw][0], closed[raw]),
            {"origin": f"EFFECTIVE closed grain map from upstream {raw}: markers -> -9999, newly inactive -> -9999, active "
                       "cells divided by the six-map sum (%.17g); row layout", "source": parsed[raw][2]})
    add(VEG_ZERO, derived_constant_map(dem_header, "0"),
        {"origin": f"derived: DEM header, every cell 0 percent (replaces the DAT's {VEG_REPLACED})",
         "replaced_source": parsed[VEG_REPLACED][2]})
    add(STYPE, derived_constant_map(dem_header, "1"), {"origin": "derived: DEM header, every cell surface type 1"})
    _rain_lf, rain_src = source(RAIN)
    rain, rain_record = PC.normalize_rain(RAIN, (upstream / CASE / RAIN).read_bytes())
    add(RAIN, rain, {"origin": "upstream, CRLF->LF + native-format normalization (recorded)", "source": rain_src,
                     "rainfall": rain_record,
                     "dat_reference": "110801w.dat (lower case in the DAT) -> 110801W.dat (unique case-insensitive match)"})
    refs = P1.referenced_files(xml)
    _require(set(refs.values()) == set(files), f"XML references {sorted(set(refs.values()))} != staged {sorted(files)}")
    return {"xml": xml, "edits": edits, "files": files, "records": records, "grain_closure": closure,
            "nodata_transform": marker_records, "selection": selection,
            "active": {**counts, "rule": "interior selected-mask value is not a missing marker",
                       "dem_nodata_on_active": 0, "active_weights_changed": 0},
            "dat_audit": audit_wise_dat(upstream)}


def prepare(output: Path, build_name: str = P1.DEFAULT_LEDGER_BUILD, upstream: Path = P1.DEFAULT_UPSTREAM,
            manifest: Path = P1.DEFAULT_MANIFEST, reference: Path = P1.DEFAULT_REFERENCE,
            selection_dir: Path = SELECTION_DIR) -> dict:
    output, upstream, reference = output.resolve(), upstream.resolve(), reference.resolve()
    pin, info, source_root = P1.verify_current_build(build_name)  # historical/uncorrected builds refused before writing
    forbidden = [reference, upstream, *P1.CASE_TREES, pin["build"], source_root, Path(selection_dir)]
    _require(not output.exists(), f"output {output} exists; a NEW directory is required")
    _require(not any(output.is_relative_to(r.resolve()) or r.resolve().is_relative_to(output) for r in forbidden),
             "output overlaps a reference, input, selection, case or build tree")
    reference_before = P1.inventory(reference)
    p = plan(upstream, manifest, reference, selection_dir)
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
            "selected_mask": p["selection"],
            "root_xml_sha256": P1.ROOT_XML_SHA256, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
            "inputs": p["records"], "nodata_transform": p["nodata_transform"], "grain_closure": p["grain_closure"],
            "active_mask": p["active"],
            "boundary_semantics": "NoData cells (inactive interior without height, ring) are closed: native "
                                  "topog_attrib.for 100-112 skips NoData neighbours; outlets need a valid lower height "
                                  "outside the active area; no outlet or height is invented",
            "build": P1.current_build_record(build_name, pin, info, source_root,
                                             source_change="inherited: dry-cell raindrop detachment/splash disabled; "
                                                           "wet branch unchanged; local rain index corrected "
                                                           "(infilt.for:71)"),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (declared derived map)", "pavement": "retained (Wise map)",
                                 "direct_dry_splash": "disabled (inherited build)", "rain_assisted_wet_detachment": "enabled",
                                 "window": "stormlength 5400 s explicit common window (not a flow-complete claim)"},
            "dat_audit": p["dat_audit"],
            "limits": ["run_mahleran.py inventories Input/input_p1 only; run prepare_wise.py --check before and after",
                       "corrected-input (selected mask) variant; not an original-input acceptance",
                       "Wise DAT calibration unrepresented"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def check_prepared(prepared: Path) -> dict:
    """Existing companion check (inventory, case inputs, XML) + Wise identity, selected mask and the build source pins."""
    out = PC.check_prepared(prepared)
    m = json.loads((prepared / "benchmark_manifest.json").read_text())
    _require(m["upstream"]["case"] == CASE, "prepared tree is not the Wise companion")
    _require(sha(prepared / "Input" / CASE / MASK) == MASK_SHA256, "the selected mask in the prepared tree changed")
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
                   "inputs": p["records"], "nodata_transform": p["nodata_transform"], "grain_closure": p["grain_closure"],
                   "active_mask": p["active"], "selected_mask": p["selection"], "dat_audit": p["dat_audit"]}
        else:
            _require(args.output is not None, "--output is required")
            r = prepare(args.output, args.build, args.upstream_root, args.manifest, args.reference)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build")}
    except PrepareError as exc:
        print(f"prepare_wise refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
