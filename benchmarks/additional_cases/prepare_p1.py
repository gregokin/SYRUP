"""Prepare, but do not run, the first additional MAHLERAN case: upstream MAHLERAN_inputs/input_p1.

What this builds is a MODERN-XML COMPANION of input_p1 for MAHLERAN v1.2.3, not a reproduction of the
supplied v1.01.4 `mahleran_input.dat`. No 1.01.4 parameter reader exists in the local MAHLERAN repository
(history starts at v1.2.3) or anywhere else readable here, so a faithful DAT -> XML translation cannot be
verified. The DAT is audited and its differences from the XML are reported (`audit_dat`); none of its
uninterpretable settings are migrated.

Effective case = pristine root `mahleran_input.xml` (Laurap1, v1.2.3) with exactly these declared edits:
  1. input/output folders: Windows -> POSIX relative paths (as Phase 7);
  2. finalInfiltrationRateDistribution normal -> deterministic (as the Phase 7 deterministic-ksat reference);
  3. particle_size_map phi_2..phi_6 -> plot1_phi{k}.asc, giving six DISTINCT supplied maps (the XML repeats
     plot1_phi1.asc for all six);
  4. vegetation-cover_map -> p1vegcover_zero.asc, an all-zero raster derived from upstream p1vegcover.asc.
Pavement, surface types, conductivity/suction/moisture, friction, rainfall, coefficients etc. are unchanged.

Inputs: byte-identical upstream files (MAHLERAN_inputs e280cbd) with ONE declared transformation, CRLF -> LF,
cross-checked to equal the local MAHLERAN Input/input_p1 copies. `p1_surface_type.asc` is absent upstream but
required by v1.2.3; it is the declared, hash-pinned supplement from the MAHLERAN reference tree.

Sources/executable: the src/nbproject/Makefile of an existing verified no-dry-splash build are copied so that
benchmarks/phase7/run_mahleran.py accepts this tree with that build unchanged (no recompilation, no compiler).
Since 2026-10-28 ONLY the corrected `*_local_rain` builds (infilt.for:71 `r2(i, j)`, author-confirmed typo fix) are
admitted for preparation (`verify_current_build`); the historical builds stay read-only identities (`verify_build`).
Elevation/routing stay fixed (update_topography=n, method 5), runtype=event (no ET/interstorm/vegetation dynamics).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase7"))
from prepare_mahleran import inventory  # noqa: E402  (same inventory run_mahleran.py checks)

# CODE_ROOT is this checkout (derived from this file's actual path; used for code and the tracked patch).
# FIXTURE_ROOT is the external, read-only data/artifact root (builds, captures, upstream inputs, historical receipts'
# relative pins): env SYRUP_FIXTURE_ROOT, default CODE_ROOT. Implementation modules are never imported from it.
CODE_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT") or CODE_ROOT).resolve()
SYRUP_ROOT = FIXTURE_ROOT  # historical name: the DATA root, never a code root
# Trees that must never be written under: actual code cases and external data cases.
CASE_TREES = tuple(dict.fromkeys([CODE_ROOT / "cases", FIXTURE_ROOT / "cases"]))
DEFAULT_UPSTREAM = SYRUP_ROOT / "cases/mahleran_inputs/source"
DEFAULT_MANIFEST = SYRUP_ROOT / "cases/mahleran_inputs/source_manifest.json"
DEFAULT_REFERENCE = Path(os.environ.get("SYRUP_MAHLERAN_REFERENCE", "/home/okin/MAHLERAN"))  # external reference tree; --reference overrides
CASE = "input_p1"

UPSTREAM_COMMIT = "e280cbd05ba37e4830e38bfea32d17b20b3e377c"
MANIFEST_SHA256 = "80f84d97078cba4cb0b6ca146e398555d497b5ff7d3f3ae52d8ded83d94a908e"
ROOT_XML_SHA256 = "6f298fe123b7c957acd4583c8baec13c1c788236427933757afd83558e56e1e3"
SURFACE_TYPE = "p1_surface_type.asc"
SURFACE_TYPE_SHA256 = "5e69486997f8fea2e3b716e454bc4e344e3a66ebc1c690f93933c123a18e12ee"
VEG_SOURCE = "p1vegcover.asc"
VEG_ZERO = "p1vegcover_zero.asc"

# Whole-application no-dry-splash builds (95 sources each, root-verified receipts).
#
# 2026-10-28 (author-confirmed MAHLERAN typo): v1.2.3 `src/Subroutines_Water/infilt.for:71` reads `r2(i, 2)` where
# `r2(i, j)` is meant. The first three entries (`ledger_v3`, `capture_7i`, `checked_linux`) were compiled from
# UNCORRECTED sources. They are kept BYTE-EXACT as read-only identities of historical prepared trees and runs
# (`verify_build`, `check_prepared`); they are NOT admitted for preparing new native cases (`verify_current_build`).
# The `*_local_rain` entries are the corrected rebuilds (exact pins from the task's corrected_build_pins.json;
# patch: benchmarks/additional_cases/patches/mahleran_local_rain_index.patch). Never rebind an old name.
BUILDS = {
    "ledger_v3": {  # historical default; retained only for read-only source identity
        "build": SYRUP_ROOT / "outputs/phase7b/mahleran_ledger_build_v3",
        "build_json_sha256": "a3c794737f467bf1c02b5d26239fa330413c55d7752c880dbaca332401b4b365",
        "executable_sha256": "2dccd6c46811e8ca9acd25e526551d780d951a55a8d35df9d7ecac6abf75fd39",
        "instrumentation": "read-only per-step sediment ledger + clipping counter (phase7b)",
    },
    "capture_7i": {
        "build": SYRUP_ROOT / "outputs/phase7i/build_capture_checked",
        "build_json_sha256": "15131c2d9ab3f8cca988061deb3e0109cb872b32cd10f6c5c2f2ea51af1a0964",
        "executable_sha256": "4bf0f01d0605a40e2475a30520d781fb8284afb72c67f6a924616abd834b87ce",
        "instrumentation": "read-only hydrology capture syrup_hydro_{static,steps,final}.txt (phase7i)",
    },
    "checked_linux": {
        "build": SYRUP_ROOT / "outputs/phase7/build_checked_linux",
        "build_json_sha256": "f06199565a4f40f090dee05a9b03d9ea5e45252d82e4b45f11480b8efa86bd84",
        "executable_sha256": "49c064f44740f54360839fcaafdc9e1ea7beeb025157a23279ab8ac24bb350cb",
        "instrumentation": "none (no-dry-splash + allocated-array diagnostic guard only)",
    },
    "ledger_local_rain": {  # CURRENT default ledger build: ledger_v3 sources + corrected infilt.for:71 r2(i, j)
        "build": SYRUP_ROOT / "outputs/additional_mahleran_cases/wise_local_rain_index_fix/build_ledger",
        "build_json_sha256": "f0917640a5de3afbae70c8bc2fcf898ca16a86c78073199ab44f80991b69fef7",
        "executable_sha256": "0d6f8533af47b62c7a5accd58d975d7d1e6e98cedc95317a118183bd04a620c6",
        "instrumentation": "read-only per-step sediment ledger + clipping counter (phase7b); local rain index "
                           "corrected (infilt.for:71 r2(i, 2) -> r2(i, j), author-confirmed 2026-10-28)",
    },
    "capture_local_rain": {  # CURRENT default capture build: capture_7i sources + corrected infilt.for:71 r2(i, j)
        "build": SYRUP_ROOT / "outputs/additional_mahleran_cases/wise_local_rain_index_fix/build_capture",
        "build_json_sha256": "a9c490f34f9759b113dcc60b33a4965b0ba75e249186141565ed8916341ba2bc",
        "executable_sha256": "be955c9122d6f06a02888a88d427aea779e0fe746a696d14ec727e0393c69d29",
        "instrumentation": "read-only hydrology capture syrup_hydro_{static,steps,final}.txt (phase7i); local rain "
                           "index corrected (infilt.for:71 r2(i, 2) -> r2(i, j), author-confirmed 2026-10-28)",
    },
}
# Preparation defaults for NEW native cases: corrected builds only. Historical names remain read-only identities.
DEFAULT_LEDGER_BUILD = "ledger_local_rain"
DEFAULT_CAPTURE_BUILD = "capture_local_rain"
CURRENT_BUILDS = frozenset({DEFAULT_LEDGER_BUILD, DEFAULT_CAPTURE_BUILD})
HISTORICAL_BUILDS = frozenset(BUILDS) - CURRENT_BUILDS
# The corrected `infilt.for` (exactly one byte differs from v1.2.3: line 71 `r2(i, 2)` -> `r2(i, j)`).
CORRECTED_INFILT_PATH = "src/Subroutines_Water/infilt.for"
CORRECTED_INFILT_SHA256 = "3fa8dcba59479944215bd71258c07ea5848a6d6cb01218e45b4d2386935f182b"
LOCAL_RAIN_INDEX_PATCH = CODE_ROOT / "benchmarks/additional_cases/patches/mahleran_local_rain_index.patch"
LOCAL_RAIN_INDEX_CORRECTION = ("infilt.for:71 rainfall index r2(i, 2) -> r2(i, j); author-confirmed typo "
                               "(2026-10-28); patch benchmarks/additional_cases/patches/mahleran_local_rain_index.patch")

XML_EDITS = (
    ("input_folder", '<input_folder value=".\\Input\\input_p1\\" />', '<input_folder value="./Input/input_p1/" />'),
    ("output_folder", '<output_folder value=".\\Output\\" />', '<output_folder value="./Output/" />'),
    ("finalInfiltrationRateDistribution", '<finalInfiltrationRateDistribution value="normal" />',
     '<finalInfiltrationRateDistribution value="deterministic" />'),
    ("vegetation-cover_map", '<vegetation-cover_map value="p1vegcover.asc" />',
     f'<vegetation-cover_map value="{VEG_ZERO}" />'),
) + tuple(
    (f"particle_size_map/phi_{k}", f"<phi_{k}>plot1_phi1.asc</phi_{k}>", f"<phi_{k}>plot1_phi{k}.asc</phi_{k}>")
    for k in range(2, 7)  # phi_1 already names plot1_phi1.asc
)
FIXED_SETTINGS = {"version": "1.2.3", "runtype": "event", "update_topography": "n",
                  "flow-routing_solution_method": "5", "rain_type": "2", "use_map_phi": "true",
                  "KE_model_type": "2", "time_step": "1.0", "stormlength": "5400.0"}
# Map elements v1.2.3 may open (MAHLERAN_storm_setting_xml.f90); empty values are not staged.
MAP_TAGS = ("dem", "rainfall_data", "rainfall-scaling_map", "vegetation-cover_map", "pavement_map",
            "surface-type_map", "final_infiltration_map", "suction_map", "drainage-map_map",
            "initial_soil-moisture_map", "saturated_soil-moisture_map", "friction_factor_map")


class PrepareError(ValueError):
    pass


def sha(data_or_path) -> str:
    data = data_or_path if isinstance(data_or_path, bytes) else Path(data_or_path).read_bytes()
    return hashlib.sha256(data).hexdigest()


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise PrepareError(message)


# ----------------------------------------------------------------------------- upstream inputs
def verify_upstream(upstream: Path, manifest_path: Path) -> dict:
    """Bind the pinned manifest, then every upstream input_p1 file to it (no extra/missing files)."""
    raw = manifest_path.read_bytes()
    _require(sha(raw) == MANIFEST_SHA256, f"source manifest {manifest_path} hash differs from the pin")
    manifest = json.loads(raw)
    _require(manifest.get("commit") == UPSTREAM_COMMIT, "manifest is not upstream commit " + UPSTREAM_COMMIT)
    listed = {k[len(CASE) + 1:]: v for k, v in manifest["files"].items() if k.startswith(CASE + "/")}
    present = {str(p.relative_to(upstream / CASE)) for p in (upstream / CASE).rglob("*") if p.is_file()}
    _require(present == set(listed), f"upstream {CASE} files differ from manifest: "
             f"extra {sorted(present - set(listed))}, missing {sorted(set(listed) - present)}")
    for name, rec in listed.items():
        data = (upstream / CASE / name).read_bytes()
        _require(len(data) == rec["bytes"] and sha(data) == rec["sha256"], f"upstream {CASE}/{name} changed")
    return listed


def lf_normalize(name: str, data: bytes) -> bytes:
    out = data.replace(b"\r\n", b"\n")
    _require(b"\r" not in out, f"{name}: bare CR remains after CRLF->LF; refusing to guess")
    return out


def read_ascii_grid(name: str, data: bytes) -> tuple[list[str], int, int, list[list[float]]]:
    """Six header records then exactly nrows rows of ncols values (later bytes are ignored, as in Fortran)."""
    lines = data.split(b"\n")
    _require(len(lines) >= 6, f"{name}: short header")
    header = [ln.decode("ascii") for ln in lines[:6]]
    keys = [h.split()[0].lower() for h in header]
    _require(keys == ["ncols", "nrows", "xllcorner", "yllcorner", "cellsize", "nodata_value"],
             f"{name}: unexpected header keys {keys}")
    ncols, nrows = int(header[0].split()[1]), int(header[1].split()[1])
    rows = []
    for ln in lines[6:6 + nrows]:
        vals = [float(t) for t in ln.decode("ascii").split()]
        _require(len(vals) == ncols, f"{name}: row with {len(vals)} values, header declares {ncols}")
        rows.append(vals)
    _require(len(rows) == nrows, f"{name}: {len(rows)} rows, header declares {nrows}")
    return header, nrows, ncols, rows


def zero_vegetation(source: bytes) -> bytes:
    """Same header, every cell 0 percent: raindrop KE uses its no-vegetation form (raindrop_detachment.for)."""
    header, nrows, ncols, rows = read_ascii_grid(VEG_SOURCE, source)
    _require(all(0.0 <= v <= 100.0 for r in rows for v in r), f"{VEG_SOURCE}: values outside 0..100 percent")
    body = ["\n".join(header)] + [" ".join(["0"] * ncols) for _ in range(nrows)]
    return ("\n".join(body) + "\n").encode("ascii")


# ----------------------------------------------------------------------------- XML
def _flatten(xml: bytes) -> dict:
    out, seen = {}, {}

    def walk(el, prefix):
        for child in el:
            key = f"{prefix}/{child.tag}"
            seen[key] = seen.get(key, 0) + 1
            key_n = f"{key}#{seen[key]}"
            out[key_n] = (dict(child.attrib), (child.text or "").strip())
            walk(child, key_n)
    root = ET.fromstring(xml)
    out["/"] = (dict(root.attrib), "")
    walk(root, "")
    return out


def effective_xml(root_xml: bytes) -> tuple[bytes, list[dict]]:
    _require(sha(root_xml) == ROOT_XML_SHA256, "reference root mahleran_input.xml differs from the audited pin")
    text = root_xml.decode("utf-8")
    edits = []
    for label, old, new in XML_EDITS:
        _require(text.count(old) == 1, f"expected exactly one {old!r} in the root XML")
        text = text.replace(old, new)
        edits.append({"element": label, "from": old, "to": new})
    out = text.encode("utf-8")
    before, after = _flatten(root_xml), _flatten(out)
    _require(set(before) == set(after), "XML element structure changed")
    changed = sorted(k for k in before if before[k] != after[k])
    expected = sorted(["/input_folder#1", "/output_folder#1", "/finalInfiltrationRateDistribution#1",
                       "/vegetation-cover_map#1"] + [f"/particle_size_map#1/phi_{k}#1" for k in range(2, 7)])
    _require(changed == expected, f"XML edits touched {changed}, expected only {expected}")
    tree = ET.fromstring(out)
    for tag, value in FIXED_SETTINGS.items():
        _require(tree.find(tag) is not None and tree.find(tag).get("value") == value,
                 f"{tag} is not {value!r}; the audited fixed-terrain event configuration changed")
    return out, edits


def referenced_files(xml: bytes) -> dict[str, str]:
    tree = ET.fromstring(xml)
    refs = {tag: tree.find(tag).get("value") for tag in MAP_TAGS if tree.find(tag) is not None}
    refs.update({f"phi_{k}": tree.find("particle_size_map").find(f"phi_{k}").text.strip() for k in range(1, 7)})
    return {k: v for k, v in refs.items() if v}


# ----------------------------------------------------------------------------- legacy DAT audit
def _num(token: str) -> float:
    return float(token.lower().replace("d", "e"))


def audit_dat(dat: bytes, root_xml: bytes) -> dict:
    """Position-anchored comparison of the 1.01.4 DAT with the v1.2.3 XML. Only rows whose identity is
    fixed by content anchors (the six phi map names) are compared; everything else is reported raw."""
    lines = dat.decode("latin-1").splitlines()
    _require(lines[0].strip() == "Parameter specification for Mahleran Version 1.01.4", "unexpected DAT header")
    names = [ln.strip() for ln in lines]
    _require(names.count("plot1_phi1") == 1, "DAT phi map anchor not found")
    i = names.index("plot1_phi1")
    _require(names[i:i + 6] == [f"plot1_phi{k}" for k in range(1, 7)], "DAT phi map names not consecutive")
    row = lambda j, n: [_num(t) for t in lines[j].split()[:n]]  # noqa: E731
    tree = ET.fromstring(root_xml)
    xml6 = lambda tag: [float(tree.find(tag).find(f"phi_{k}").text) for k in range(1, 7)]  # noqa: E731
    grain = {"a": (i + 9, "Raindrop_detachment_a_parameter_size"),
             "b": (i + 10, "Raindrop_detachment_b_parameter_size"),
             "c": (i + 11, "Raindrop_detachment_c_parameter_size"),
             "max": (i + 12, "Raindrop_detachment_max_parameter_size"),
             "d": (i + 13, "Raindrop_detachment_d_parameter_size")}
    coeffs = {}
    for key, (j, tag) in grain.items():
        d_vals, x_vals = row(j, 6), xml6(tag)
        coeffs[key] = {"dat_line": j + 1, "dat": d_vals, "xml": x_vals, "equal": d_vals == x_vals,
                       "dat_over_xml": [d / x if x else None for d, x in zip(d_vals, x_vals)]}
    xml_maps = [tree.find("particle_size_map").find(f"phi_{k}").text.strip() for k in range(1, 7)]
    return {
        "status": "audit only; v1.01.4 parameter reader unavailable, so DAT line semantics are NOT verified",
        "dat_sha256_lf": sha(dat),
        "anchored_maps": {"dat_phi_maps": names[i:i + 6], "root_xml_phi_maps": xml_maps},
        "anchored_grain_coefficients": coeffs,
        "d_used_only_by_splash_transport": True,
        "uninterpreted_lines": {str(n + 1): lines[n] for n in range(1, i) if lines[n].strip()},
        "notes": [
            "Lines 2-10 plausibly follow the old file-name order (dem, veg, rain, ksat, rmask, pavement, cover) "
            "of shared_data.f90 and the dead read_*_map.for routines; inferred, not verified.",
            "Four-value rows match the old 4-surface-type arrays (ksave(4) etc.); the XML uses 1 type with "
            "different ksat/suction/moisture values. Only friction 21.45 and drainage 0.05 coincide.",
            "DAT '152.0d-6' vs XML active_layer_sensitivity 1.52E-6: 100x if they are the same quantity; unknown.",
            "Original 2022 root XML used stormlength 1630 s and routing method 1; 5400 s/method 5 came from "
            "later CSNV-era edits. This companion keeps 5400 s/method 5 as in the Phase 7 reference.",
        ],
    }


# ----------------------------------------------------------------------------- build binding
def verify_build(name: str) -> tuple[dict, dict, Path]:
    _require(name in BUILDS, f"unknown build {name!r}; choose from {sorted(BUILDS)}")
    pin = BUILDS[name]
    raw = (pin["build"] / "build.json").read_bytes()
    _require(sha(raw) == pin["build_json_sha256"], f"{name}: build.json differs from the root-verified pin")
    info = json.loads(raw)
    _require(info["status"] == "built" and info["executable_sha256"] == pin["executable_sha256"],
             f"{name}: build receipt is not the pinned completed build")
    _require(sha(pin["build"] / "mahleran") == pin["executable_sha256"], f"{name}: executable changed")
    source_root = Path(info["source_root"])
    bad = [n for n, h in info["source_sha256"].items() if not (source_root / n).is_file() or sha(source_root / n) != h]
    _require(not bad, f"{name}: build sources changed: {bad[:5]}")
    return pin, info, source_root


def verify_current_build(name: str) -> tuple[dict, dict, Path]:
    """PREPARATION admission (new native cases): `verify_build` plus the local-rain-index correction guard.

    Refuses, before anything is written, (a) any name outside CURRENT_BUILDS -- the historical `ledger_v3`,
    `capture_7i` and `checked_linux` were compiled from the uncorrected `r2(i, 2)` source and stay read-only
    identities -- and (b) any pinned receipt or source tree whose `infilt.for` is not the corrected file. There is
    no fallback: a missing or changed corrected build is a setup failure, never a reason to use an old build."""
    _require(name in BUILDS, f"unknown build {name!r}; choose from {sorted(BUILDS)}")
    _require(name in CURRENT_BUILDS,
             f"build {name!r} is a HISTORICAL build compiled from the uncorrected infilt.for (r2(i, 2) typo); new "
             f"native preparations admit only {sorted(CURRENT_BUILDS)} (ledger default {DEFAULT_LEDGER_BUILD!r}, "
             f"capture default {DEFAULT_CAPTURE_BUILD!r}); historical names remain read-only identities")
    pin, info, source_root = verify_build(name)
    recorded = info["source_sha256"].get(CORRECTED_INFILT_PATH)
    _require(recorded == CORRECTED_INFILT_SHA256,
             f"{name}: build receipt records {CORRECTED_INFILT_PATH} = {recorded}, not the corrected "
             f"{CORRECTED_INFILT_SHA256}; refusing to prepare with an uncorrected build")
    _require(sha(source_root / CORRECTED_INFILT_PATH) == CORRECTED_INFILT_SHA256,
             f"{name}: {source_root / CORRECTED_INFILT_PATH} is not the corrected infilt.for")
    return pin, info, source_root


def current_build_record(name: str, pin: dict, info: dict, source_root: Path, **extra) -> dict:
    """The `build` block written into a prepared tree's benchmark_manifest.json (existing keys unchanged, the
    correction recorded explicitly). Callers pass `verify_current_build` results only."""
    _require(name in CURRENT_BUILDS and info["source_sha256"].get(CORRECTED_INFILT_PATH) == CORRECTED_INFILT_SHA256,
             f"{name}: build record requested for a build that did not pass verify_current_build")
    return {"name": name, "dir": str(pin["build"]), "build_json_sha256": pin["build_json_sha256"],
            "executable_sha256": pin["executable_sha256"], "source_root": str(source_root),
            "n_sources": len(info["source_sha256"]), "instrumentation": pin["instrumentation"],
            "infilt_for_sha256": CORRECTED_INFILT_SHA256, "local_rain_index_correction": LOCAL_RAIN_INDEX_CORRECTION,
            **extra}


# ----------------------------------------------------------------------------- driver
def plan(upstream: Path, manifest: Path, reference: Path) -> dict:
    """All checks and derived bytes, writing nothing."""
    verify_upstream(upstream, manifest)
    root_xml = (reference / "mahleran_input.xml").read_bytes()
    xml, edits = effective_xml(root_xml)
    files, records = {}, []
    for key, fname in sorted(referenced_files(xml).items()):
        if fname == SURFACE_TYPE:
            data = (reference / "Input" / CASE / fname).read_bytes()
            _require(sha(data) == SURFACE_TYPE_SHA256, f"{fname}: reference supplement differs from pin")
            records.append({"xml_key": key, "file": fname, "origin": "MAHLERAN reference supplement (absent upstream)",
                            "sha256": sha(data)})
        elif fname == VEG_ZERO:
            src = lf_normalize(VEG_SOURCE, (upstream / CASE / VEG_SOURCE).read_bytes())
            data = zero_vegetation(src)
            records.append({"xml_key": key, "file": fname, "origin": f"derived: every cell of upstream {VEG_SOURCE} -> 0",
                            "upstream_sha256": sha((upstream / CASE / VEG_SOURCE).read_bytes()), "sha256": sha(data)})
        else:
            original = (upstream / CASE / fname).read_bytes()
            data = lf_normalize(fname, original)
            local = reference / "Input" / CASE / fname
            _require(local.is_file() and local.read_bytes() == data,
                     f"{fname}: LF-normalized upstream bytes differ from the reference copy")
            if fname.endswith(".asc"):
                read_ascii_grid(fname, data)
            records.append({"xml_key": key, "file": fname, "origin": "upstream, CRLF->LF",
                            "upstream_sha256": sha(original), "sha256": sha(data),
                            "equals_reference_copy": True})
        _require(fname not in files or files[fname] == data, f"{fname} referenced with different content")
        files[fname] = data
    headers = {n: read_ascii_grid(n, d)[0] for n, d in files.items() if n.endswith(".asc")}
    shapes = {n: [h.split()[1] for h in hdr[:2]] + [float(hdr[4].split()[1])] for n, hdr in headers.items()}
    _require(len({json.dumps(v) for v in shapes.values()}) == 1, f"raster headers disagree: {shapes}")
    dat = lf_normalize("mahleran_input.dat", (upstream / CASE / "mahleran_input.dat").read_bytes())
    return {"xml": xml, "edits": edits, "files": files, "records": records,
            "dat_audit": audit_dat(dat, root_xml), "grid": shapes}


def prepare(output: Path, build_name: str = DEFAULT_LEDGER_BUILD, upstream: Path = DEFAULT_UPSTREAM,
            manifest: Path = DEFAULT_MANIFEST, reference: Path = DEFAULT_REFERENCE) -> dict:
    output, upstream, reference = output.resolve(), upstream.resolve(), reference.resolve()
    pin, info, source_root = verify_current_build(build_name)  # refuses historical/uncorrected builds before writing
    forbidden = [reference, upstream, *CASE_TREES, pin["build"], source_root]
    _require(not output.exists(), f"output {output} exists; a NEW directory is required")
    _require(not any(output.is_relative_to(r.resolve()) or r.resolve().is_relative_to(output) for r in forbidden),
             "output overlaps a reference, input, case or build tree")
    reference_before = inventory(reference)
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
        _require(inventory(reference) == reference_before, "reference tree changed during preparation")
        report = {
            "status": "prepared, no storm executed; independent review pending",
            "case": "MAHLERAN_inputs/input_p1 modern-XML companion (NOT a v1.01.4 DAT reproduction)",
            "reference_root": str(reference), "copy_root": str(output),
            "original_sha256": reference_before, "prepared_sha256": inventory(stage),
            "upstream": {"repository": "https://github.com/john-wainwright/MAHLERAN_inputs",
                         "commit": UPSTREAM_COMMIT, "manifest": str(manifest), "manifest_sha256": MANIFEST_SHA256},
            "root_xml_sha256": ROOT_XML_SHA256, "effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"],
            "inputs": p["records"], "grid": p["grid"],
            "build": current_build_record(build_name, pin, info, source_root,
                                          source_change="inherited: dry-cell raindrop detachment/splash disabled; wet "
                                                        "branch unchanged; local rain index corrected (infilt.for:71)"),
            "process_contract": {"elevation": "fixed (update_topography=n)", "routing": "fixed (method 5)",
                                 "runtype": "event (no interstorm/ET/vegetation dynamics)",
                                 "vegetation_cover": "zero (declared derived map)", "pavement": "retained",
                                 "direct_dry_splash": "disabled", "rain_assisted_wet_detachment": "enabled",
                                 "grain_maps": "six distinct supplied maps"},
            "dat_audit": p["dat_audit"],
            "limits": ["legacy replay in SYRUP is unlimited-supply fixed-composition, not finite-bed qualification",
                       "deterministic conductivity is a declared choice; the heterogeneous normal realization is not used",
                       "DAT settings without a verified parser are reported, never migrated"],
        }
        (stage / "benchmark_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, help="NEW prepared MAHLERAN tree (required unless --audit-only)")
    ap.add_argument("--build", choices=sorted(BUILDS), default=DEFAULT_LEDGER_BUILD,
                    help=f"corrected build for the NEW tree (admitted: {sorted(CURRENT_BUILDS)}; historical names are "
                         "recognized only to be refused before anything is written)")
    ap.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    ap.add_argument("--audit-only", action="store_true", help="verify and print the audit; write nothing")
    args = ap.parse_args(argv)
    try:
        if args.audit_only:
            p = plan(args.upstream_root.resolve(), args.manifest, args.reference.resolve())
            out = {"effective_xml_sha256": sha(p["xml"]), "xml_edits": p["edits"], "inputs": p["records"],
                   "dat_audit": p["dat_audit"]}
        else:
            _require(args.output is not None, "--output is required")
            r = prepare(args.output, args.build, args.upstream_root, args.manifest, args.reference)
            out = {k: r[k] for k in ("status", "copy_root", "effective_xml_sha256", "build")}
    except PrepareError as exc:
        print(f"prepare_p1 refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
