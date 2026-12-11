"""双臂对称共享 8 维强化学习任意点位抓取仿真包。"""

from .scene_builder import (
    ARM_JOINT_NAMES,
    CUBE_HALF_SIZE,
    FINGERTIP_OFFSET,
    GRIPPER_JOINT_NAME,
    SIDES,
    build_dual_arm_grasp_model,
    build_dual_arm_grasp_spec,
)

__all__ = [
    "ARM_JOINT_NAMES",
    "CUBE_HALF_SIZE",
    "FINGERTIP_OFFSET",
    "GRIPPER_JOINT_NAME",
    "SIDES",
    "build_dual_arm_grasp_model",
    "build_dual_arm_grasp_spec",
]
