"""MJCF + arm4 -> calibrated camera pair -> synchronized RGB and joint commands.

Class catalog: Rig owns simulation data, calibration, and per-arm servo state.
Defaults come from scene.xml and arm4.xml. UI targets are in radians internally.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

from ttt.arm4_models import arm4_path

HERE = Path(__file__).resolve().parent
OPTICAL = np.diag([1., -1., -1.])
ARM_POSITIONS = {"left": (-.22, .25, -.05), "right": (.22, .25, -.05)}
ARM_YAW_DEG = {"left": -90., "right": 90.}


class Rig:
    """model/data/renderer: MuJoCo resources. intrinsics/camera/arms: calibration.
    groups: side -> actuator IDs. width/height: actual RGB dimensions.
    """

    def __init__(self, width=1280, height=720, dual=True, model_name="arm4"):
        self.width, self.height = width, height
        spec = mj.MjSpec.from_file(str(HERE / "scene.xml"))
        base_model = spec.compile()
        base_data = mj.MjData(base_model)
        mj.mj_forward(base_model, base_data)
        left, right = (base_data.camera(side) for side in ARM_POSITIONS)
        self.camera = np.eye(4)
        self.camera[:3, :3] = left.xmat.reshape(3, 3) @ OPTICAL
        self.camera[:3, 3] = left.xpos
        offset = self.camera[:3, :3].T @ (right.xpos - left.xpos)
        if offset[0] <= 0 or not np.allclose(offset[1:], 0) or not np.allclose(left.xmat, right.xmat):
            raise ValueError("Stereo cameras must be parallel with a positive optical X baseline")
        self.baseline = float(offset[0])
        fovy = float(base_model.camera("left").fovy[0])
        if not np.isclose(fovy, base_model.camera("right").fovy[0]):
            raise ValueError("Stereo cameras must share intrinsics")
        focal = height / (2 * np.tan(np.deg2rad(fovy) / 2))
        self.intrinsics = np.array([[focal, 0, (width - 1) / 2],
                                    [0, focal, (height - 1) / 2], [0, 0, 1]])
        self.arms = {}
        for group, (side, position) in enumerate(ARM_POSITIONS.items(), 1):
            transform = np.eye(4)
            yaw = np.deg2rad(ARM_YAW_DEG[side])
            cosine, sine = np.cos(yaw), np.sin(yaw)
            transform[:3, :3] = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
            transform[:3, 3] = position
            self.arms[side] = transform
            if dual:
                self.attach_arm(spec, side, self.camera @ transform, group, model_name)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        self.groups = {
            side: np.flatnonzero(self.model.actuator_group == group)
            for group, side in enumerate(ARM_POSITIONS, 1)
        } if dual else {}
        mj.mj_forward(self.model, self.data)
        for side in self.groups:
            self.enable(side, False)
        self.renderer = mj.Renderer(self.model, height=height, width=width)

    @staticmethod
    def attach_arm(spec, side, world_from_arm, group, model_name="arm4"):
        arm = mj.MjSpec.from_file(str(arm4_path(model_name, scene=False)))
        arm.body("base_link").pos = [0, 0, 0]
        for actuator in arm.actuators:
            actuator.group = group
        quaternion = np.empty(4)
        mj.mju_mat2Quat(quaternion, world_from_arm[:3, :3].flatten())
        mount = spec.worldbody.add_frame(pos=world_from_arm[:3, 3], quat=quaternion)
        spec.attach(arm, prefix=f"{side}_", frame=mount)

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
        return tuple(self.render(side) for side in ARM_POSITIONS)

    def step(self, pair_fps):
        count = max(1, round(1 / (pair_fps * self.model.opt.timestep)))
        mj.mj_step(self.model, self.data, nstep=count)
        mj.mj_forward(self.model, self.data)

    def close(self):
        self.renderer.close()
