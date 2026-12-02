"""Compatibility entry for the calibration program now in control2."""
from pathlib import Path
import sys

root = str(Path(__file__).resolve().parents[2])
if root not in sys.path:
    sys.path.insert(0, root)

def main(argv=None):
    from control2.calibration_app import main as run
    return run(argv)

if __name__ == "__main__":
    raise SystemExit(main())
