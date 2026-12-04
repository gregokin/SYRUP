"""Path setup for the damping event/layered tests, which import helper modules of the floating-pond suites by bare name (`fpond_builders`, `case`, ...). Added in the publication integration so the directory
can be collected on its own (the inherited tests relied on sys.path entries inserted by sibling suites collected earlier)."""
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(T / "phase2_floating_pond"), str(T / "phase2_floating_checkpoint"), str(T / "pond_event")]
