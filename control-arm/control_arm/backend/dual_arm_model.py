"""Shared T-shaped assembly -> left/right arm4 joints, fingertips and actuators.

The XML owns the shoulder geometry and camera poses. Each arm reuses the
latest CAD meshes and joint definitions. The optional PSO markers have no
collision and are initialized at their respective fingertips by the controller.
"""

from pathlib import Path

import mujoco as mj
import numpy as np

if __package__:
    from .arm4_models import arm4_path
else:
    from arm4_models import arm4_path

SCENE = Path(__file__).with_name("upper_body.xml")
SIDES = ("left", "right")
VARIANT = "arm4_final_gripper"
# Nominal center of the distal fingertip gap at J8=0, in joint7 coordinates [m].
FINGERTIP = (.140, -.081, .015)
BALL_RADIUS = .024
BALL_COLORS = {"left": (.16, .75, 1, .85), "right": (1, .35, .12, .85)}


def dual_arm_spec(scene=SCENE, *, dual=True, markers=False, mounts=None, variants=None,
                  torso=True):
    spec = mj.MjSpec.from_file(str(scene))
    if not torso:
        for geom in tuple(spec.body("torso").geoms):
            geom.delete()
    if dual:
        for group, side in enumerate(SIDES, 1):
            variant = variants[side] if variants else VARIANT
            if variant is None:
                continue
            arm = mj.MjSpec.from_file(str(arm4_path(variant, scene=False)))
            arm.body("base_link").pos = [0, 0, 0]
            arm.body("joint7").add_site(name="gripper_tip", pos=FINGERTIP,
                                        size=[.004, 0, 0], rgba=(*BALL_COLORS[side][:3], 1))
            for body in arm.bodies:
                if body.joints:
                    body.gravcomp = 1
            for actuator in arm.actuators:
                actuator.group = group
            mount = spec.frame(f"{side}_mount")
            if mounts and side in mounts:
                mount.pos, mount.quat = mounts[side]
            spec.attach(arm, prefix=f"{side}_", frame=mount)
            if markers:
                ball = spec.worldbody.add_body(name=f"{side}_target", mocap=True)
                ball.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0],
                              rgba=BALL_COLORS[side], contype=0, conaffinity=0)

    return spec


def build_dual_arm(scene=SCENE, *, dual=True, markers=False, mounts=None, variants=None,
                   torso=True):
    model = dual_arm_spec(scene, dual=dual, markers=markers, mounts=mounts, variants=variants,
                          torso=torso).compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def arm_actuators(model, side, *, gripper=False):
    return np.array([model.actuator(f"{side}_joint{i}_pos").id
                     for i in range(1, 9 if gripper else 8)])


