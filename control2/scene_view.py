"""Shared scene selection, calibration lookup and forward-kinematic viewport."""
from math import degrees
from types import SimpleNamespace

from control_arm.backend.tracker.simulation import BALL_BODY
from control_arm.model import Scene
from control_arm.records import digest
from control_arm.viewport import Viewport

from .pose_calibration import Axis, CalibrationFile

DEFAULT_SCENE = "dual"
MODELS = {"dual": "双臂 · arm4_final_gripper", "arm4": "单臂 · arm4",
          "arm4_final_gripper": "单臂 · arm4_final_gripper", "arm4_final": "单臂 · arm4_final"}


def scene_choices(archive):
    return {**MODELS, **{f"scene:{ref}": f"装配 · {ref}" for ref in archive.list("scenes")},
            **{f"model:{ref}": f"模型 · {ref}" for ref in archive.list("models")}}


def load_scene(name, archive):
    scene = Scene(name, archive)
    if not (scene.builtin or scene.assembly_config is not None or scene.joint_layout is not None):
        raise ValueError("请先在工作台「模型 → 关节管理」明确保存控制组，再加载这个模型")
    groups = {g: {j.key: Axis(degrees(scene.model.jnt_range[j.id, 0]), degrees(scene.model.jnt_range[j.id, 1]))
                  for j in scene.axes[g]} for g in scene.groups}
    if any(not entries for entries in groups.values()):
        raise ValueError("控制组缺少可标定的旋转关节")
    version = digest(repr((scene.model_ref, scene.tcp_base_hash,
                           [scene.registry.signature(g) for g in scene.groups])).encode())
    file = CalibrationFile.for_scene(archive.root / "pose_calibration", name, version, groups)
    scene.inactive_markers.update(scene.markers.values())
    scene.inactive_markers.add(BALL_BODY)
    scene.stereo_mocap = None
    return scene, file


def highlight(scene, group):
    model = scene.model
    owner = {int(model.jnt_bodyid[j.id]): g for g, axes in scene.axes.items() for j in axes}
    for body in range(1, model.nbody):
        owner.setdefault(body, owner.get(int(model.body_parentid[body])))
    return frozenset(body for body, arm in owner.items() if arm == group)


def preview(scene, session, qpos):
    return SimpleNamespace(session=session, scene=scene, mode="hardware", qpos=qpos,
                           arms={g: SimpleNamespace(target=None, source=None) for g in scene.groups},
                           mocap=scene.data.mocap_pos)


class CalibrationViewport(Viewport):
    def home(self):
        super().home()
        if self.view is not None and len(self.view.scene.groups) == 2 and not self.view.scene.assembly:
            self.camera.distance = 1.55
