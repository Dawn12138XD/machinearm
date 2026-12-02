"""Control2 uses the adjacent Control Arm runtime and model assets."""
from pathlib import Path
import sys

runtime = str(Path(__file__).resolve().parents[1] / "control-arm")
if runtime not in sys.path:
    sys.path.insert(0, runtime)
