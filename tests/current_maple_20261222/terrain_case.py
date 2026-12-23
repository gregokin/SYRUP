"""Owned, authored imported-elevation package for the current-MAPLE (4b90cbaf) terrain profile tests.

Built from the public `docs/manuals/examples/native_leaf_calendar_cli/case` package (never edited): the copy switches
`topography.base` to `imported` and adds `import.elevation` pointing at a small ESRI ASCII grid written into the case's own
`source/` directory. Optional `fixed_base` sections are authored only through the native MAPLE schema. Nothing is
substituted for a native object; the genuine bundle, resolver, compiler and loader run on these files.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import yaml

CANDIDATE = Path(__file__).resolve().parents[2]
EXAMPLE = CANDIDATE / "docs" / "manuals" / "examples" / "native_leaf_calendar_cli" / "case"
NY, NX, DX = 4, 6, 0.25


class ConfiguredBundleError(RuntimeError):
    """The bundle IS configured but unusable or not the imported MAPLE origin: a setup failure, never a skip."""


def configured_bundle() -> Path | None:
    target = os.environ.get("SYRUP_CURRENT_MAPLE_BUNDLE")
    if not target:
        return None
    path = Path(target).resolve()
    if not path.is_dir():
        raise ConfiguredBundleError(f"SYRUP_CURRENT_MAPLE_BUNDLE {target!r} is not a directory")
    import maple
    if (path / "source" / "src" / "maple") != Path(maple.__file__).resolve().parent:
        raise ConfiguredBundleError(f"this process imported MAPLE from {maple.__file__}, not from {path}")
    return path


def elevation_grid() -> np.ndarray:
    """(NY, NX) south-to-north surface elevation in metres: a gentle west-to-east ramp plus a small bump (within nz * dz)."""
    x = (np.arange(NX) + 0.5) * DX
    y = (np.arange(NY) + 0.5) * DX
    z = 0.20 + 0.04 * (x[None, :] / x.max()) + 0.01 * np.exp(-((x[None, :] - 0.75) ** 2 + (y[:, None] - 0.5) ** 2) / 0.05)
    return np.broadcast_to(z, (NY, NX)).astype(np.float64)


def write_ascii_grid(path: Path, z: np.ndarray) -> None:
    lines = [f"ncols {z.shape[1]}", f"nrows {z.shape[0]}", "xllcorner 0.0", "yllcorner 0.0", f"cellsize {DX}", "NODATA_value -9999"]
    lines += [" ".join(repr(float(v)) for v in row) for row in z[::-1]]  # ESRI ASCII is north-first
    path.write_text("\n".join(lines) + "\n")


def build_case(tmp: Path, *, fixed_base: dict | None = None, mutate=None) -> Path:
    case = tmp / "case"
    shutil.copytree(EXAMPLE, case)
    (case / "source").mkdir()
    write_ascii_grid(case / "source" / "elevation.asc", elevation_grid())
    raw = yaml.safe_load((case / "case.yaml").read_text())
    # the native schema requires the perturbation section on every case; the public example's own section is retained
    raw["topography"] = {"base": "imported", "nz": int(raw["topography"]["nz"]), "perturbation": raw["topography"]["perturbation"]}
    raw["import"] = {"elevation": {"source": {"path": "source/elevation.asc", "format": "ascii_grid", "value_units": "m"}}}
    if fixed_base is not None:
        raw["fixed_base"] = fixed_base
    if mutate is not None:
        mutate(raw)
    (case / "case.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    return case
