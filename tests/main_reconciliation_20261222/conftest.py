"""Path setup for the main reconciliation regressions (reuses the floating-pond builders by bare name, like tests/pond_donor_limiter)."""
import sys
from pathlib import Path

T = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(T / "phase2_floating_pond_schemes"), str(T / "phase2_floating_pond")]
# established native Windowed/bucket pair fixtures (windowed_helpers imports pond_helpers by bare name)
sys.path[len(sys.path):] = [str(T / "pond_windowed"), str(T / "pond_event")]
