"""Explicit masked-input opt-in for a Plot 1-schema case (first user: the Abbott 300700 companion).

A strict Plot 1 recipe never reaches this module. A recipe that declares the optional `masked_input` section admits
legacy inputs whose interior cells with a NODATA rainfall-scaling weight (legacy `rmask < 0`) are INACTIVE:

* the DEM must hold actual finite heights on EVERY cell (ring and inactive interior included); a missing height is
  refused (no terrain placeholder, no gap filling) -- the full DEM and the full rainfall-scaling map are kept for the
  native D4 boundary choice, and every negative-scaling neighbour is a native export receiver;
* every masked property map (rainfall scaling, pavement, saturated moisture, the six grain maps) must hold nodata on
  EXACTLY the inactive interior cells and a valid value on every active cell; active values are never changed;
* inactive cells receive documented BED-ONLY placeholders so the actual MAPLE compiler can build its bed there:
  grain fractions (and theta_sat) of the first active cell (MAPLE row-major order), pavement 0 (no rescaling) and a
  rainfall weight 0. They are never hydraulic: the routing graph, the column parameters and the rainfall field use
  the active mask, inactive cells start with no soil water, and the authoritative record is the sidecar `active` /
  `inactive_interior` arrays;
* routing uses the existing `build_routing_graph` opt-in policies declared by the recipe (`routing`), forwarded
  unchanged; nothing is filled, carved or overflowed.

Every check here runs from the recipe and the MAHLERAN input files BEFORE anything is staged or written.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from maple_syrup.case_import import (
    CLASS_IDS,
    Plot1ImportError,
    _crop_step,
    _resolve_input_folder,
    _source_dict,
    _xml_value,
    parse_mahleran_xml,
    resolve_legacy_options,
    resolve_particle_size_maps,
)

__all__ = [
    "MASKED_KEY",
    "POLICY",
    "POLICY_MISSING_TERRAIN",
    "missing_terrain",
    "read_masked_dem",
    "write_bed_placeholder_package",
    "MaskedInputs",
    "masked_fields",
    "masked_report",
    "masked_routing_request",
    "precheck_masked_inputs",
    "read_masked_field",
    "validate_masked_section",
]

MASKED_KEY = "masked_input"
POLICY = "rainfall_scaling_nodata_inactive"
# Task H: the SAME masked policy plus missing DEM heights admitted ONLY on inactive interior cells and the ring. Those
# cells get a bed-only placeholder elevation (the RFID minimum-active-elevation rule, written as a prepared NPY bed
# source); the raw DEM with its nodata stays the hydraulic routing / source authority.
POLICY_MISSING_TERRAIN = "rainfall_scaling_nodata_inactive_missing_terrain"
TERRAIN_PLACEHOLDER_RULE = "minimum_active_elevation_bed_only"
PLACEHOLDER_RULE = "first_active_cell_values_bed_only"
_SECTION_KEYS = {"policy", "nodata_value", "expected_n_active", "expected_n_inactive", "inactive_bed_placeholder",
                 "routing"}
_SECTION_KEYS_BY_POLICY = {POLICY: _SECTION_KEYS,
                           POLICY_MISSING_TERRAIN: _SECTION_KEYS | {"inactive_terrain_placeholder"}}
_ROUTING_KEYS = ("allow_masked_nodata", "allow_pit_storage", "allow_flat_storage")
# Placeholder of each masked field on inactive cells: structural zero (no rain, no pavement rescaling) or the value of
# the first active cell (a valid positive theta_sat and a closed grain composition for the MAPLE bed only).
_ZERO_PLACEHOLDER = ("plot1.pavement_cover", "plot1.rainfall_scaling")


def validate_masked_section(section: Any) -> dict[str, Any]:
    """Strict validation of the recipe's `masked_input` section (no unknown key, policy or flag)."""
    policy = section.get("policy") if isinstance(section, dict) else None
    if policy not in _SECTION_KEYS_BY_POLICY:
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.policy must be one of {sorted(_SECTION_KEYS_BY_POLICY)}, got {policy!r}")
    keys = _SECTION_KEYS_BY_POLICY[policy]
    if set(section) != keys:
        raise Plot1ImportError(f"recipe: {MASKED_KEY} must be a mapping with exactly keys {sorted(keys)}, got "
                               f"{sorted(section)}")
    if policy == POLICY_MISSING_TERRAIN and section["inactive_terrain_placeholder"] != TERRAIN_PLACEHOLDER_RULE:
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.inactive_terrain_placeholder must be {TERRAIN_PLACEHOLDER_RULE!r}, "
                               f"got {section['inactive_terrain_placeholder']!r}")
    nodata = section["nodata_value"]
    if isinstance(nodata, bool) or not isinstance(nodata, (int, float)) or not math.isfinite(nodata):
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.nodata_value must be a finite number, got {nodata!r}")
    for key in ("expected_n_active", "expected_n_inactive"):
        value = section[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise Plot1ImportError(f"recipe: {MASKED_KEY}.{key} must be a positive integer, got {value!r}")
    if section["inactive_bed_placeholder"] != PLACEHOLDER_RULE:
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.inactive_bed_placeholder must be {PLACEHOLDER_RULE!r}, got "
                               f"{section['inactive_bed_placeholder']!r}")
    routing = section["routing"]
    if not isinstance(routing, dict) or set(routing) != set(_ROUTING_KEYS):
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.routing must have exactly keys {sorted(_ROUTING_KEYS)}")
    for key in _ROUTING_KEYS:
        if not isinstance(routing[key], bool):
            raise Plot1ImportError(f"recipe: {MASKED_KEY}.routing.{key} must be bool, got {routing[key]!r}")
    if not routing["allow_masked_nodata"]:
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.routing.allow_masked_nodata must be true for a masked case")
    if routing["allow_flat_storage"] and not routing["allow_pit_storage"]:
        raise Plot1ImportError(f"recipe: {MASKED_KEY}.routing.allow_flat_storage needs allow_pit_storage")
    record = {"policy": policy, "nodata_value": float(nodata), "expected_n_active": int(section["expected_n_active"]),
              "expected_n_inactive": int(section["expected_n_inactive"]), "inactive_bed_placeholder": PLACEHOLDER_RULE,
              "routing": {key: bool(routing[key]) for key in _ROUTING_KEYS}}
    if policy == POLICY_MISSING_TERRAIN:  # key present only for the missing-terrain policy: the G record is unchanged
        record["inactive_terrain_placeholder"] = TERRAIN_PLACEHOLDER_RULE
    return record


def missing_terrain(declared: dict[str, Any] | None) -> bool:
    return declared is not None and declared.get("policy") == POLICY_MISSING_TERRAIN


@dataclass
class MaskedInputs:
    declared: dict[str, Any]
    active: np.ndarray  # (ny, nx) bool, MAPLE south-first
    nodata: float
    first_active: tuple[int, int]  # MAPLE (row, col) of the first active cell, row-major
    maps: dict[str, str]  # role -> file name of the checked inputs
    source_sha256: dict[str, str]
    active_ranges: dict[str, list[float]]
    placeholders: dict[str, Any] = field(default_factory=dict)
    terrain_known: np.ndarray | None = None  # missing-terrain policy: interior cells with a DEM height
    bed_source: np.ndarray | None = None  # missing-terrain policy: bed-only elevation source (m)


def precheck_masked_inputs(recipe) -> MaskedInputs:
    """Read the recipe's XML and the original legacy rasters (reads only) and refuse, before anything is staged,
    any masked input this policy does not admit."""
    from maple_syrup.rfid_case import read_legacy_grid

    declared = recipe.masked_input
    if declared is None:
        raise Plot1ImportError("precheck_masked_inputs needs a recipe with a masked_input section")
    xml_path = recipe.mahleran_root / recipe.xml_name
    if not xml_path.is_file():
        raise Plot1ImportError(f"MAHLERAN XML not found: {xml_path}")
    xml = parse_mahleran_xml(xml_path)
    options = resolve_legacy_options(xml)
    input_dir = _resolve_input_folder(recipe.mahleran_root, _xml_value(xml, "input_folder"))
    if input_dir.resolve() != (recipe.mahleran_root / recipe.expected_input_folder).resolve():
        raise Plot1ImportError(f"XML input_folder resolves to {input_dir}, not the recipe's")
    selection = resolve_particle_size_maps(tuple(options["particle_size_map_references"]), recipe.corrected_maps)
    files = {m["xml_key"]: m["file"] for m in options["maps"]}
    roles = {"dem": files["dem"], "rainfall_scaling": files["rainfall-scaling_map"], "pavement": files["pavement_map"],
             "theta_sat": files["saturated_soil-moisture_map"],
             **{cid: name for cid, name in zip(CLASS_IDS, selection["selected_maps"], strict=True)}}
    nodata = declared["nodata_value"]
    grids, sha = {}, {}
    for role, name in roles.items():
        path = input_dir / name
        if not path.is_file():
            raise Plot1ImportError(f"masked input {role} {name} not found in {input_dir}")
        header, grid = read_legacy_grid(path)
        if (int(header["nrows"]), int(header["ncols"])) != (recipe.legacy_nrows, recipe.legacy_ncols):
            raise Plot1ImportError(f"{name}: grid {header['nrows']} x {header['ncols']} differs from the recipe")
        if float(header["nodata_value"]) != nodata:
            raise Plot1ImportError(f"{name}: header nodata {header['nodata_value']!r} differs from the declared {nodata!r}")
        grids[role] = np.ascontiguousarray(grid[::-1])  # MAPLE south-first
        sha[role] = hashlib.sha256(path.read_bytes()).hexdigest()
    interior = (slice(1, -1), slice(1, -1))
    dem = grids["dem"]
    if not np.all(np.isfinite(dem)):
        raise Plot1ImportError("the DEM holds non-finite values")
    if np.any(dem == nodata) and not missing_terrain(declared):
        raise Plot1ImportError(
            f"the DEM holds {int(np.sum(dem == nodata))} nodata/missing height(s); the masked policy keeps the actual "
            "full DEM and admits no terrain placeholder (an ACTIVE missing height is never admitted)")
    rm = grids["rainfall_scaling"][interior]
    if not np.all(np.isfinite(rm)):
        raise Plot1ImportError("rainfall-scaling map holds non-finite values")
    active = rm != nodata
    if np.any(rm[active] <= 0.0):
        raise Plot1ImportError(f"{int(np.sum(rm[active] <= 0.0))} interior rainfall-scaling value(s) are neither the "
                               "nodata marker nor positive; the inactive set would be ambiguous")
    n_active, n_inactive = int(active.sum()), int((~active).sum())
    if (n_active, n_inactive) != (declared["expected_n_active"], declared["expected_n_inactive"]):
        raise Plot1ImportError(f"{n_active} active / {n_inactive} inactive interior cells; the recipe declares "
                               f"{declared['expected_n_active']} / {declared['expected_n_inactive']}")
    active_missing = (dem[interior] == nodata) & active
    if active_missing.any():  # never admitted by any policy: refused before anything is staged
        rows_m, cols_m = np.nonzero(active_missing)
        raise Plot1ImportError(f"{int(active_missing.sum())} ACTIVE cell(s) have no DEM height (nodata/missing height), "
                               f"MAPLE (row, col) {[(int(r), int(c)) for r, c in zip(rows_m, cols_m, strict=True)][:10]}")
    ranges = {"pavement": (0.0, 100.0), "theta_sat": (0.0, 1.0), **{cid: (0.0, 1.0) for cid in CLASS_IDS}}
    active_ranges = {"rainfall_scaling": [float(rm[active].min()), float(rm[active].max())]}
    for role, (lo, hi) in ranges.items():
        values = grids[role][interior]
        missing = values == nodata
        if not np.array_equal(missing, ~active):
            raise Plot1ImportError(f"{roles[role]}: nodata on {int(missing.sum())} interior cell(s) does not coincide with "
                                   f"the {n_inactive} inactive (rainfall-scaling nodata) cells "
                                   f"({int(np.sum(missing & active))} active cell(s) hold nodata)")
        good = values[active]
        if not np.all(np.isfinite(good)) or np.any(good < lo) or np.any(good > hi) or (role == "theta_sat" and np.any(good <= 0.0)):
            raise Plot1ImportError(f"{roles[role]}: an active value lies outside the valid range [{lo}, {hi}]")
        active_ranges[role] = [float(good.min()), float(good.max())]
    rows, cols = np.nonzero(active)
    return MaskedInputs(declared=dict(declared), active=np.ascontiguousarray(active), nodata=float(nodata),
                        first_active=(int(rows[0]), int(cols[0])), maps=roles, source_sha256=sha,
                        active_ranges=active_ranges)


def read_masked_field(recipe, case_dir, relpath: str, masked: MaskedInputs, name: str, *, kind, units, semantics,
                      value_range, label):
    """MAPLE's own `read_source` of one staged masked raster. Its nodata must be exactly the inactive interior;
    active values are returned unchanged (percent -> fraction as `_read_field`), inactive cells get the declared
    bed-only placeholder. Returns `(full, interior)` objects with `.values` (and `.nodata_mask` for `full`)."""
    from maple.case_tools.importers.readers import read_source
    from maple.core.parameters.case_import import resolve_imported_field, validate_imported_field

    del semantics  # the class-fraction / continuous semantics are enforced by the explicit checks below
    spec = resolve_imported_field({"source": _source_dict(relpath, kind, units), "transforms": [_crop_step(recipe)]},
                                  label)
    violations = validate_imported_field(spec, label)
    if violations:
        raise Plot1ImportError("; ".join(violations))
    full = read_source(spec.source, case_dir, label)
    if full.values.shape != (recipe.legacy_nrows, recipe.legacy_ncols):
        raise Plot1ImportError(f"{label}: grid shape {full.values.shape} differs from the recipe")
    mask = np.asarray(full.nodata_mask, dtype=bool)
    if not np.array_equal(mask[1:-1, 1:-1], ~masked.active):
        raise Plot1ImportError(f"{label}: MAPLE's nodata cells differ from the inactive interior")
    factor = {"percent": 0.01}.get(units, 1.0)
    values = np.asarray(full.values, dtype=np.float64)
    interior = values[1:-1, 1:-1] * factor
    good = interior[masked.active]
    if not np.all(np.isfinite(good)):
        raise Plot1ImportError(f"{label}: non-finite active value")
    if value_range is not None and (np.any(good < value_range[0]) or np.any(good > value_range[1])):
        raise Plot1ImportError(f"{label}: an active value lies outside {value_range}")
    placeholder = 0.0 if label in _ZERO_PLACEHOLDER else float(interior[masked.first_active])
    masked.placeholders[label] = {"file": name, "inactive_value": placeholder,
                                  "rule": "structural zero" if label in _ZERO_PLACEHOLDER else
                                  f"value of the first active cell (MAPLE row, col) {list(masked.first_active)}"}
    filled = np.ascontiguousarray(np.where(masked.active, interior, placeholder))
    full_out = SimpleNamespace(values=np.where(mask, masked.nodata, values), nodata_mask=mask)
    return full_out, SimpleNamespace(values=filled)


def read_masked_dem(recipe, case_dir, relpath: str, masked: MaskedInputs):
    """Missing-terrain policy only: MAPLE's `read_source` of the staged raw DEM. Its nodata may lie only on inactive
    interior cells and the ring (checked against the precheck). Returns `(full, interior)` like `_read_field`, both
    holding the RAW heights with the nodata sentinel (the hydraulic / source authority), plus the bed-only source."""
    from maple.case_tools.importers.readers import read_source
    from maple.core.parameters.case_import import resolve_imported_field, validate_imported_field

    if not missing_terrain(masked.declared):
        raise Plot1ImportError("read_masked_dem needs the declared missing-terrain policy")
    label = "plot1.dem"
    spec = resolve_imported_field({"source": _source_dict(relpath, "length", "m"), "transforms": [_crop_step(recipe)]},
                                  label)
    violations = validate_imported_field(spec, label)
    if violations:
        raise Plot1ImportError("; ".join(violations))
    full = read_source(spec.source, case_dir, label)
    if full.values.shape != (recipe.legacy_nrows, recipe.legacy_ncols):
        raise Plot1ImportError(f"{label}: grid shape {full.values.shape} differs from the recipe")
    mask = np.asarray(full.nodata_mask, dtype=bool)
    if np.any(mask[1:-1, 1:-1] & masked.active):
        raise Plot1ImportError(f"{label}: an ACTIVE cell has no height in MAPLE's read")
    raw = np.where(mask, masked.nodata, np.asarray(full.values, dtype=np.float64))
    interior = np.ascontiguousarray(raw[1:-1, 1:-1])
    known = ~mask[1:-1, 1:-1]
    placeholder = float(interior[masked.active].min())
    bed_source = np.ascontiguousarray(np.where(known, interior, placeholder))
    masked.placeholders["terrain"] = {
        "rule": TERRAIN_PLACEHOLDER_RULE, "value_m": placeholder, "n_cells": int((~known).sum()),
        "cells_maple_rc": [[int(r), int(c)] for r, c in zip(*np.nonzero(~known), strict=True)],
        "n_ring_nodata": int(mask.sum() - (~known).sum()),
        "scope": "MAPLE bed source ONLY (inactive interior cells without a height); never hydraulic terrain: the raw "
                 "DEM with its nodata (legacy_full_elevation_m / elevation_source_m) is the routing and source authority"}
    masked.terrain_known = known
    masked.bed_source = bed_source
    return SimpleNamespace(values=raw, nodata_mask=mask), SimpleNamespace(values=interior)


def bed_source_relpath() -> str:
    from maple_syrup.rfid_case import DERIVED_DEM_PATH

    return DERIVED_DEM_PATH


def write_bed_placeholder_package(audit) -> dict[str, Any]:
    """Missing-terrain policy only: the RFID prepared-NPY pattern (`rfid_case._case_config`, the same derived codes /
    placeholder-DEM NPY paths) for the MAPLE package; the strict Plot 1 writer is untouched."""
    import yaml

    from maple_syrup.case_import import _sha256_bytes, _sha256_file
    from maple_syrup.rfid_case import DERIVED_CODES_PATH, DERIVED_DEM_PATH, _case_config

    for relpath, array in ((DERIVED_CODES_PATH, audit.composition_codes), (DERIVED_DEM_PATH, audit.elevation_source_m)):
        path = audit.case_dir / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            np.save(handle, np.ascontiguousarray(array), allow_pickle=False)
    text = _MISSING_TERRAIN_HEADER + yaml.safe_dump(_case_config(audit), sort_keys=False)
    case_yaml = audit.case_dir / "case.yaml"
    with case_yaml.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return {"case_yaml": str(case_yaml), "case_yaml_sha256": _sha256_bytes(text.encode("utf-8")),
            "composition_codes_sha256": _sha256_file(audit.case_dir / DERIVED_CODES_PATH),
            "elevation_bed_placeholder_sha256": _sha256_file(audit.case_dir / DERIVED_DEM_PATH)}


_MISSING_TERRAIN_HEADER = (
    "# GENERATED by maple_syrup.case_import + masked_case (masked Plot1-schema case, missing-terrain policy) -- do not edit.\n"
    "# Bed elevation of inactive interior cells WITHOUT a DEM height is a documented bed-only placeholder; see\n"
    "# syrup/plot1_import_report.json (masked_input.placeholders.terrain).\n"
)


def masked_fields(masked: MaskedInputs) -> dict[str, np.ndarray]:
    fields = {"active": np.ascontiguousarray(masked.active), "inactive_interior": np.ascontiguousarray(~masked.active)}
    if missing_terrain(masked.declared):  # arrays added only for the missing-terrain policy
        fields["terrain_known"] = np.ascontiguousarray(masked.terrain_known)
        fields["elevation_bed_placeholder_m"] = masked.bed_source
    return fields


def masked_report(masked: MaskedInputs, final_fractions: np.ndarray, pavement: np.ndarray, bed) -> dict[str, Any]:
    inactive = ~masked.active
    rows, cols = np.nonzero(inactive)
    return {
        "declared": masked.declared,
        "n_active": int(masked.active.sum()), "n_inactive_interior": int(inactive.sum()),
        "inactive_cells_maple_rc": [[int(r), int(c)] for r, c in zip(rows, cols, strict=True)],
        "first_active_cell_maple_rc": list(masked.first_active),
        "checked_sources": {"files": masked.maps, "sha256": masked.source_sha256, "active_ranges": masked.active_ranges},
        "placeholders": masked.placeholders,
        "inactive_bed_composition": [float(v) for v in final_fractions[rows[0], cols[0]]] if inactive.any() else None,
        "inactive_pavement_fraction": float(pavement[inactive].max()) if inactive.any() else None,
        "terrain": ("actual DEM heights on every cell (no terrain placeholder); MAPLE elevation = DEM + datum offset"
                    if not missing_terrain(masked.declared) else
                    "raw DEM with nodata kept as the hydraulic/source authority; MAPLE elevation = bed source + datum "
                    "offset, the bed source equal to the raw DEM on every cell with a height and the declared bed-only "
                    "placeholder elsewhere (placeholders.terrain)"),
        "hydraulics": "inactive cells are excluded: routing graph active mask (legacy rmask >= 0), column active mask, "
                      "zero rainfall weight and zero initial soil water; negative-scaling neighbours export",
        "maple_mask_limitation": ("the compiled MAPLE masks label every interior cell empirical_core; the inactive "
                                  "cells' grain composition is a bed-only placeholder and the authoritative record is "
                                  "the sidecar `inactive_interior`. Not qualified for a wind handoff."),
        "bed_vertical_extent_m": float(bed.vertical_extent_m),
    }


def masked_routing_request(report: dict[str, Any], *, allow_masked_nodata: bool, allow_pit_storage: bool,
                           allow_flat_storage: bool) -> dict[str, bool] | None:
    """The routing policy a caller requested for a verified case. A masked case needs its DECLARED policy requested
    exactly (an omitted or different opt-in is refused, never dropped or widened); a strict case refuses the masked
    opt-in. Returns the declared policy for a masked case, None for a strict one."""
    requested = {"allow_masked_nodata": allow_masked_nodata, "allow_pit_storage": allow_pit_storage,
                 "allow_flat_storage": allow_flat_storage}
    for key, value in requested.items():
        if not isinstance(value, bool):
            raise Plot1ImportError(f"{key} must be bool, got {value!r}")
    record = report.get(MASKED_KEY)
    if record is None:
        if allow_masked_nodata:
            raise Plot1ImportError("allow_masked_nodata requested for a case without a masked_input import")
        return None
    declared = dict(record["declared"]["routing"])
    if requested != declared:
        raise Plot1ImportError(f"the masked case declares routing {declared}; requested {requested}")
    return declared
