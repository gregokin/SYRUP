import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "phase2_floating_pond"), str(HERE.parents[0] / "pond_event"), str(HERE.parents[0] / "pond_method5"), str(HERE.parents[0] / "phase2_floating_event_daily_bridge"), str(HERE.parents[0] / "phase2_floating_event_lifecycle"),
                str(HERE.parents[0] / "phase2_floating_daily"), str(HERE.parents[0] / "phase2_floating_checkpoint"), str(HERE.parents[0] / "phase2_native_floating_soil")]
