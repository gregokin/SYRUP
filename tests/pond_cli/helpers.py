import json
import os
import subprocess
import sys
from pathlib import Path

HEAD = """schema: maple_syrup.pond_run/1
case:
  kind: verified_plot1
  dir: {case}
  avalanching: disabled
"""


def write(tmp: Path, name: str, case: Path, solver: str, *, backend="numpy", end_s=4.0, report_every_s=2.0, extra_event="", tail="", out=None, rain="", max_dt=0.5):
    out = out or f"out_{name}"
    text = HEAD.format(case=case) + solver + f"backend: {backend}\ntime: {{max_dt_s: {max_dt}}}\n{rain}event:\n  end_s: {end_s}\n{extra_event}output:\n  dir: {out}\n  report_every_s: {report_every_s}\n  final_arrays: true\n" + tail
    p = tmp / f"{name}.yaml"
    p.write_text(text)
    return p


def cli(*args, check=False):
    r = subprocess.run([sys.executable, "-m", "maple_syrup.pond_experiment", *map(str, args)], capture_output=True, text=True, env=os.environ.copy(), timeout=900)
    if check:
        assert r.returncode == 0, (r.stdout, r.stderr)
    return r


def summary(tmp: Path, out: str):
    return json.loads((tmp / out / "summary.json").read_text())


DRY = "rainfall:\n  kind: constant\n  start_s: 0\n  end_s: 1\n  intensity_mm_per_h: 0.0\n"
