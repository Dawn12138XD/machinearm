"""scene.xml + runtime.py snapshot -> calibrated stereo cameras -> two RGB images.

Class catalog: Rig owns simulation data, calibration, and per-arm servo state.
The cameras and arm mounts share the T-shaped PSO assembly. UI targets are radians.
"""
from pathlib import Path

import mujoco as mj
import numpy as np

from ..dual_arm_model import SIDES, arm_actuators, build_dual_arm

HERE = Path(__file__).resolve().parent
OPTICAL = np.diag([1., -1., -1.])
SCENE = HERE / "scene.xml"
CAMERA_HOUSING_GROUP = 2  # visible in the workbench; masked from the cameras
BALL_BODY = "target"
BALL_SITE = "target_center"
BALL_GEOM = "stereo_ball"


def add_camera_housing(spec):
    torso = spec.body("torso")
    centers = [np.asarray(spec.camera(side).pos).copy() for side in SIDES]
    housing = dict(type=mj.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0,
                   group=CAMERA_HOUSING_GROUP)
    center = np.mean(centers, axis=0)
    torso.add_geom(name="stereo_bracket", pos=center+[-.040, 0, -.037],
                   size=[.025, .071, .029], rgba=[.18, .23, .28, 1], **housing)
    torso.add_geom(name="stereo_mount", pos=center+[-.040, 0, 0],
                   size=[.022, .084, .021], rgba=[.11, .15, .20, 1], **housing)
    for side, center in zip(SIDES, centers):
        torso.add_geom(name=f"stereo_{side}_camera", pos=center+[-.015, 0, 0],
                       size=[.018, .027, .027], rgba=[.25, .33, .40, 1], **housing)
        torso.add_geom(name=f"stereo_{side}_lens", pos=center,
                       type=mj.mjtGeom.mjGEOM_CYLINDER, size=[.017, .009, 0],
                       quat=[2**-.5, 0, 2**-.5, 0], rgba=[.18, .64, .74, 1],
                       contype=0, conaffinity=0, group=CAMERA_HOUSING_GROUP)


class Rig:
    """model/data/renderer: MuJoCo resources. intrinsics/camera/arms: calibration.
    groups: side -> actuator IDs. width/height: actual RGB dimensions.
    """

    def __init__(self, width=1280, height=720, dual=True, *, model=None):
        self.width, self.height = width, height
        if model is None:
            self.model, self.data = build_dual_arm(SCENE, dual=dual)
        else:
            self.model, self.data = model, mj.MjData(model)
            mj.mj_forward(model, self.data)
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
        self.groups = ({side: arm_actuators(self.model, side, gripper=True) for side in SIDES}
                       if dual and model is None else {})
        for side in self.groups:
            self.enable(side, False)
        self.renderer = mj.Renderer(self.model, height=height, width=width)
        self.options = mj.MjvOption()
        self.options.geomgroup[CAMERA_HOUSING_GROUP] = 0

    def update_snapshot(self, view):
        self.data.qpos[:] = view.qpos
        self.data.mocap_pos[:] = view.mocap
        mj.mj_forward(self.model, self.data)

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
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.options)
        return self.renderer.render()

    def capture(self):
        return tuple(self.render(side) for side in SIDES)

    def step(self, pair_fps):
        count = max(1, round(1 / (pair_fps * self.model.opt.timestep)))
        mj.mj_step(self.model, self.data, nstep=count)
        mj.mj_forward(self.model, self.data)

    def close(self):
        self.renderer.close()
