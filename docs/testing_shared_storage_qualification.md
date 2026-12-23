# Testing: the explicit shared-storage qualification lane

Three modules in `tests/conservative_water` are cross-project qualification
tests, not self-contained SYRUP tests. They import the actual MAPLE test tree,
two of them import the real MASY native fixtures, and the two device modules
require Root-issued metadata fixtures that no source file defines.

Tested setup in which the default collection reproduced exactly three
collection errors from these modules (investigation
`agent_handoffs/tasks/collection_imports_20261031/root_findings.md`): SYRUP
`feature/subsurface-hydrology` at `deb60c29` with the recorded dirty working
tree, MAPLE HEAD `963b06ad` imported editable from `/home/okin/MAPLE/src` by
`/home/okin/MAPLE/.venv` (pytest 9.1.1), SYRUP `pythonpath = ["src"]`. No
statement is made about other historical runs or snapshots.

The root `conftest.py` provides an explicit, opt-in lane for them. The default
run keeps exactly these three files out of collection *before* they are
imported and says so. That is not a pass, a skip, or an acceptance of their
physics. Their files, test bodies and source identities are unchanged.

| Module | Lane | Needs |
| --- | --- | --- |
| `tests/conservative_water/test_windowed_shared_avalanche.py` | `cpu` | MAPLE `tests.unit`, `tests.windowed_wind` helpers |
| `tests/conservative_water/test_windowed_shared_device_physical.py` | `device` | MAPLE `tests.windowed_wind_gpu`, `tests.gpu_cpu_equivalence`, `tests.phase22b`; MASY `fixture_dense_alternation`, `fixture_dense_production`; Root fixture `device_water_runtime_bounds`; CuPy and a CUDA device |
| `tests/conservative_water/test_windowed_shared_device_qualification.py` | `device` | as above, with Root fixture `device_water_qualification_budget` |
| `tests/conservative_water/test_windowed_shared_device_c64_qualification.py` | `device` | as above plus MAPLE `tests.windowed_wind_gpu.test_device_k1_dimension`, with Root fixture `device_water_c64_qualification_budget` (added 2026-12-22 by the main reconciliation; see `docs/integration/main-reconciliation-20261222.md`) |

Reconciliation note (2026-12-22): the C64 device module from frontier `61dcf61`
is a fourth gated module. Statements below about "three" modules describe the
original harness; the default lane now keeps all four out of collection before
import. Its physical selectors have NOT been run; gating is not acceptance.

## Options

```
--shared-storage-qualification=none|cpu|device|all   (default none)
--shared-storage-maple-root=DIR    MAPLE repository root (src/maple + tests/); required by every lane
--shared-storage-masy-root=DIR     MASY repository root (src/masy + tests/native); required by the device lane
```

Behaviour:

- `none`: the three modules are excluded before import. The header and the
  terminal summary list them as "NOT selected (not run, not passed, not
  skipped)". Every other test in `tests/conservative_water`, including the
  ordinary source and device-admission tests, is collected as before.
- Naming a gated module explicitly without its lane is a collection **error**
  with an actionable message; the module is still not imported. With pytest
  9.1.1 an explicit file exits 2 (collection interrupted) and an explicit
  `file::node` id exits 4 (the same custom collection error, then "found no
  collectors" for the node). Neither imports the module.
- `cpu` selects the avalanche module only; `device` selects the two device
  modules only; `all` selects all three. Whatever a lane does not select is
  still reported as not selected.
- Roots given without a lane, a MASY root given to the `cpu` lane, or an
  unknown lane value are usage errors.
- Gated files are identified against the conftest's own directory
  (`HARNESS_ROOT`), never against pytest's configurable rootdir. `--rootdir`,
  an alternate `-c` config or a mixed-root collection therefore cannot bypass
  the gate (a review probe showed the earlier rootdir-based gate could be
  bypassed that way while the summary still said "NOT selected").

## What enabling a lane validates

Before anything is added to `sys.path`:

1. The MAPLE root must be a directory containing `src/maple/__init__.py` and
   the exact helper test files the lane imports (`MAPLE_REQUIRED_FILES` in
   `conftest.py`).
2. The `maple` package the interpreter actually resolves must live at
   `<MAPLE root>/src/maple`. A mismatch is refused: the lane never rebinds
   `maple` to another checkout and never changes which tree is tested.
3. A regular (`__init__.py`) package named `tests` from anywhere else is
   refused, because MAPLE's helpers are reached through the `tests` namespace.
4. For the device lane, the MASY root must contain `src/masy/__init__.py` and
   the two fixture files, and no other `masy`, `fixture_dense_alternation` or
   `fixture_dense_production` may already be imported or importable.

The declared roots are then *appended* to `sys.path` (MAPLE root; MASY `src`
and `tests/native`), so they shadow nothing. Afterwards the harness checks,
with `importlib.util.find_spec` only, that `tests.unit`, `tests.windowed_wind`,
`tests.gpu_cpu_equivalence`, `tests.windowed_wind_gpu`, `tests.phase22b`,
`masy` and the two fixture modules resolve to exactly the declared locations
(a merged namespace with a foreign portion is refused). No helper test module,
fixture module, MAPLE physics module or native provider is imported by the
harness itself; loading them later is part of collecting the selected tests.

Passing these checks means the imports can be bound. It is not a qualification
of any run, and no check here loads a provider "as proof".

## Root-issued fixtures (device lane)

`device_water_runtime_bounds` and `device_water_qualification_budget` are
genuine requirements of the two device modules
(`docs/windowed_shared_device_water.md`,
`docs/conservative_water/windowed_device_water_qualification.md`). They carry
independently qualified **current** source/runtime contracts. The harness
defines no default, placeholder, fake ABI or positive value for them and does
not skip the tests when they are absent.

Delivery, not proof: an explicitly registered pytest plugin is only the
prerequisite mechanism by which Root hands those fixture objects to the tests.
Registering a plugin authorizes nothing and proves nothing. The contracts it
carries are still validated by the production validators in
`maple_syrup.windowed_shared_bed_device` (frontier reservation, source-roster
hashes against real loaded origins, runtime/primitive/excluded-operation
contracts), which refuse missing, stale or mismatching values before any
physical mutation. Example:

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/path/to/root_contracts \
  <MAPLE .venv-cupy python> -m pytest -p root_device_water_contracts \
  --shared-storage-qualification=device \
  --shared-storage-maple-root=<MAPLE root> --shared-storage-masy-root=<MASY root> \
  tests/conservative_water/test_windowed_shared_device_qualification.py
```

where `root_device_water_contracts.py` defines the two fixtures from the real
contracts of the exact source pair under test. When a gated device test is
collected and a required fixture is absent, its setup errors (hook runs
`tryfirst`) with a message naming the fixture and this document, before any
GPU fixture runs. The provider must be an explicitly registered plugin outside
the SYRUP `tests/` tree and not the root conftest; the terminal summary records
which module and file provided each fixture. Any source roster inside such a
contract must be issued against the exact files being tested; never rebind an
old contract, lock or runtime identity to changed sources.

GPU tests still skip through MAPLE's own `cupy` fixture when CuPy or a CUDA
device is unavailable; a skip makes no claim.

## Example invocations

CPU lane against the MAPLE tree this interpreter imports:

```
PYTHONDONTWRITEBYTECODE=1 /path/to/MAPLE/.venv/bin/python -m pytest -p no:cacheprovider \
  --shared-storage-qualification=cpu --shared-storage-maple-root=/path/to/MAPLE \
  tests/conservative_water/test_windowed_shared_avalanche.py
```

Device lane collection only (no Root plugin): collects, then errors at setup
when run, as described above.

```
PYTHONDONTWRITEBYTECODE=1 /path/to/MAPLE/.venv-cupy/bin/python -m pytest -p no:cacheprovider --collect-only \
  --shared-storage-qualification=device --shared-storage-maple-root=/path/to/MAPLE \
  --shared-storage-masy-root=/path/to/MASY tests/conservative_water
```

## Prerequisite in MAPLE

The CPU module imports `maple.surface.topographic_commit.closed_windowed_commit`
indirectly through MAPLE's `tests/windowed_wind/test_w4_closed_native_commit.py`.
In MAPLE `963b06ad` (file SHA256 `68b6d4dc…000c1`) that module could not be
imported cold: its appended water-image initialization indexed the physical
module roster unconditionally after the original operator image had already
refused (`KeyError` at the then lines 3955/3969).

The reviewed correction (module initialization only; all function/class ASTs
and positive rosters unchanged) and its fresh-process regressions are in
`agent_handoffs/tasks/collection_fixes_20261031/`. Root applied it to the exact
live MAPLE preimage as an uncommitted local source patch (record
`agent_handoffs/tasks/collection_fixes_20261031/native_applied.json`: after
SHA256 `bbf1e4a4…e0aa9`, base HEAD `963b06ad`, protected simulation runtime
untouched). The portable form is `patches/maple_closed_windowed_import.patch`
(Root-generated). This adopts no qualification lock and rebinds no runtime or
source identity: the accepted shared-storage qualification still names MAPLE
`39bcf79e`, and the current-MAPLE lock refusals in the ordinary suite remain
explicit, not waived.

## Harness regression tests

`tests/collection_compat/` is part of the default `testpaths`:

- `test_shared_storage_lane_units.py` loads the root conftest under its own
  module name and checks the gated set, lane table, true-owning-directory use
  in the hooks, explicit-request detection, root/layout/mismatch refusals,
  origin conflict refusals and the messages, using temporary directories only.
- `test_shared_storage_lane_subprocess.py` runs `python -m pytest` as a
  subprocess (60 s timeout per quick check): default exclusion before import
  with the visible report, ordinary tests unaffected, explicit gated request
  errors without import (file: exit 2; `file::node`: exit 4), changed
  `--rootdir` for directory and explicit-file collection, an alternate `-c`
  config plus `--rootdir` against a temporary copy of the conftest with a
  one-line forbidden-import sentinel at a gated path (test infrastructure
  only; no Native stand-in), usage errors for missing/invalid/mismatching
  roots, and (opt-in through `SYRUP_SHARED_STORAGE_MAPLE_ROOT` /
  `SYRUP_SHARED_STORAGE_MASY_ROOT`) the genuine-root collection and the
  explicit refusal of absent Root fixtures. Those opt-in checks verify
  collection and refusal only.

## Non-package conftest note

SYRUP's suites use non-package `conftest.py` files that pytest imports under
the single module name `conftest`; `tests/phase2` reads its own through
`from conftest import ...`. The root conftest is loaded first and is replaced
in `sys.modules` by each later suite conftest, so it has no import-time side
effects, defines no fixtures and is only reached through pytest's registered
hooks. Adding `tests/collection_compat` at the end of `testpaths` adds no
conftest and leaves the existing order intact.
