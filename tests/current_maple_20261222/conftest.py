"""Path setup for the current-MAPLE (4b90cbaf) terrain profile tests (`terrain_case` is imported by bare name)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parents[1] / "phase15_recharge"))  # established `ncpcases.yaml_for` layered-water fixture
