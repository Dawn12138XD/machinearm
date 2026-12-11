"""Launch a Control2 page."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Control2 机械臂工作台")
    parser.add_argument("page", choices=("joint", "calibration", "spatial"))
    args = parser.parse_args(sys.argv[1:2])
    if args.page == "calibration":
        from .calibration_app import main as launch
    else:
        from .joint_app import main as launch
        return launch(sys.argv[2:], spatial=args.page == "spatial")
    return launch(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
