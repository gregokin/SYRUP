import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE.parents[0]
sys.path[:0] = [str(HERE), str(T / "phase2_floating_pond_schemes"), str(T / "phase2_floating_pond"), str(T / "pond_event"), str(T / "pond_method5"), str(T / "phase2_floating_checkpoint"),
                str(T / "phase2_floating_event_daily_bridge"), str(T / "phase2_floating_event_lifecycle"), str(T / "phase2_floating_daily"), str(T / "phase2_native_floating_soil"),
                str(T / "phase2_floating_event_daily_bridge_cuda"), str(T / "phase2_floating_event_lifecycle_cuda"), str(T / "phase2_floating_event_refresh_cuda"), str(T / "phase2_floating_event_refresh"),
                str(T / "phase2_floating_checkpoint_cuda"), str(T / "phase2_floating_context_checkpoint"), str(T / "phase2_compact_soil_profile"), str(T / "pond_windowed"), str(T / "pond_checkpoint")]
