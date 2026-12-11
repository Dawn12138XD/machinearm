"""Offline dependency and packaged-resource checks for start.bat --check."""
from importlib.util import find_spec
from pathlib import Path
import sys


def main():
    modules = ("mujoco", "numpy", "scipy", "PySide6", "pyqtgraph", "serial", "yaml", "torch",
               "gymnasium", "onnx", "onnxruntime", "ultralytics", "cv2", "lap", "trimesh",
               "fast_simplification", "tensorboard")
    missing = [module for module in modules if find_spec(module) is None]
    root = Path(__file__).resolve().parents[1]
    files = ("firmware/CMakeLists.txt", "firmware/main.c", "models/arm4/scene.xml",
             "models/arm4/scene_final.xml", "models/arm4/scene_final_gripper.xml",
             "models/policies/ppo/best_model.pt", "models/policies/sac/best_model.pt",
             "models/vision/yolo11n.pt")
    absent = [name for name in files if not (root/name).is_file()]
    if missing or absent:
        for name in missing:
            print("Missing Python module:", name, file=sys.stderr)
        for name in absent:
            print("Missing packaged resource:", name, file=sys.stderr)
        return 1
    from .model import Scene
    counts = [f"{name}:{len(Scene(name).registry.joints)}" for name in
              ("arm4", "arm4_final", "arm4_final_gripper", "dual")]
    print(f"Dependencies OK ({len(modules)}); model joints " + ", ".join(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
