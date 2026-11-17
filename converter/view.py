#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MuJoCo Robot Arm Interactive Viewer
--------------------------------------------------
Launches an interactive visualization window for the converted
robot arm with full physics simulation, joint control sliders,
and free camera navigation.
"""

import os
import sys
import argparse
import mujoco
import mujoco.viewer


def main():
    parser = argparse.ArgumentParser(description="Launch MuJoCo interactive viewer.")
    parser.add_argument(
        "--scene",
        default=r"..\models\arm4\scene.xml",
        help="Path to scene.xml or robot.xml (default: ..\models\arm4\scene.xml)",
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    scene_path = os.path.abspath(os.path.join(base_dir, args.scene))

    if not os.path.exists(scene_path):
        print(f"[Error] Model file not found: {scene_path}")
        print("Please run converter.py first to generate the model!")
        sys.exit(1)

    print("=" * 60)
    print("      MuJoCo Robot Interactive Simulation Viewer      ")
    print("=" * 60)
    print(f"Loading scene: {scene_path}")
    print("Controls:")
    print("  - Left click + drag  : Rotate camera")
    print("  - Right click + drag : Pan camera")
    print("  - Scroll wheel       : Zoom")
    print("  - Spacebar           : Pause / Resume simulation")
    print("  - Backspace          : Reset simulation state")
    print("  - Ctrl + Right click : Apply physical perturbation force")
    print("-" * 60)

    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    # Launch native GUI viewer
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
