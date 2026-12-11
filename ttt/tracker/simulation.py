"""MJCF + arm4 -> calibrated camera pair -> synchronized RGB and joint commands.

Class catalog: Rig owns simulation data, calibration, and per-arm servo state.
The cameras and arm mounts share the T-shaped PSO assembly. UI targets are radians.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

from ttt.dual_arm_model import SIDES, arm_actuators, build_dual_arm

HERE = Path(__file__).resolve().parent
OPTICAL = np.diag([1., -1., -1.])


class Rig:
    """model/data/renderer: MuJoCo resources. intrinsics/camera/arms: calibration.
    groups: side -> actuator IDs. width/height: actual RGB dimensions.
    """

    def __init__(self, width=1280, height=720, dual=True):
        self.width, self.height = width, height
        self.model, self.data = build_dual_arm(HERE / "scene.xml", dual=dual)
        left, right = (self.data.camera(side) for side in SIDES)
        self.camera = np.eye(4)
        self.camera[:3, :3] = left.xmat.reshape(3, 3) @ OPTICAL
        self.camera[:3, 3] = left.xpos
        offset = self.camera[:3, :3].T @ (right.xpos - left.xpos)
        if offset[0] <= 0 or not np.allclose(offset[1:], 0) or not np.allclose(left.xmat, right.xmat):
            raise ValueError("Stereo cameras must be parallel with a positive optical X baseline")
        self.baseline = float(offset[0])
        fovy = float(self.model.camera("left").fovy[0])
        if not np.isclose(fovy, self.model.camera("right").fovy[0]):
            raise ValueError("Stereo cameras must share intrinsics")
        focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
        self.intrinsics = np.array([[focal, 0, (width - 1) / 2],
                                    [0, focal, (height - 1) / 2], [0, 0, 1]])
        self.arms = {}
        optical_from_world = np.linalg.inv(self.camera)
        for side in SIDES:
            mount = self.data.site(f"{side}_mount_reference")
            transform = np.eye(4)
            transform[:3, :3] = mount.xmat.reshape(3, 3)
            transform[:3, 3] = mount.xpos
            self.arms[side] = optical_from_world @ transform
        self.groups = {side: arm_actuators(self.model, side, gripper=True) for side in SIDES} if dual else {}
        for side in self.groups:
            self.enable(side, False)
        self.renderer = mj.Renderer(self.model, height=height, width=width)

    def enable(self, side, enabled):
        ids = self.groups[side]
        mask = 1 << int(self.model.actuator_group[ids[0]])
        if enabled:
            joints = self.model.actuator_trnid[ids, 0]
            self.data.ctrl[ids] = self.data.qpos[self.model.jnt_qposadr[joints]]
            self.model.opt.disableactuator &= ~mask
        else:
            self.model.opt.disableactuator |= mask

    def render(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def capture(self):
        return tuple(self.render(side) for side in SIDES)

    def step(self, pair_fps):
        count = max(1, round(1 / (pair_fps * self.model.opt.timestep)))
        mj.mj_step(self.model, self.data, nstep=count)
        mj.mj_forward(self.model, self.data)

    def close(self):
        self.renderer.close()
