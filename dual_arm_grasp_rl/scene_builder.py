"""基于 MjSpec 的双臂任意高度支撑面抓取场景构建与物理体检模块。

职责：
    1. 加载 `ttt/upper_body.xml` 躯干与 `control-arm/models/arm4/arm4_final_gripper.xml` 双臂；
    2. 为左右夹爪补充可物理接触的指垫碰撞盒（fixed jaw + moving jaw）及 `gripper_tip` TCP 站点；
    3. 构建主工作台、左右可变高度支撑台（mocap_pos 动态调节高度）与两个带自由关节的待抓方块；
    4. 提供基础几何与物理稳定性体检函数。
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import mujoco as mj
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
UPPER_BODY_XML = REPO_ROOT / "ttt" / "upper_body.xml"
ARM_GRIPPER_XML = REPO_ROOT / "control-arm" / "models" / "arm4" / "arm4_final_gripper.xml"

SIDES: Tuple[str, str] = ("left", "right")
ARM_JOINT_NAMES: Tuple[str, ...] = tuple(f"joint{i}" for i in range(1, 8))
GRIPPER_JOINT_NAME: str = "joint8"

# 夹爪指尖中心在 joint7 局部坐标系下的名义偏移 [m]
FINGERTIP_OFFSET = np.array([0.135, -0.078, 0.015], dtype=np.float64)

# 双臂桌面准备姿态（由带关节居中正则的 7-DoF IK 解算，各关节距限位 >= 0.27 rad）
HOME_Q = {
    "left": np.array([-1.6913, -1.5639, -0.5957, -0.7238, 2.0151, -1.1965, -1.1951], dtype=np.float64),
    "right": np.array([0.8384, 0.8560, -2.6141, -1.2552, 2.8715, -0.8433, 2.0402], dtype=np.float64),
}
GRIPPER_OPEN_Q: float = -0.22

# 待抓方块半边长 [m]（边长 2.2 cm，适配夹爪最大 ~3.18 cm 内净开口）与支撑台半高 [m]
CUBE_HALF_SIZE: float = 0.011
PEDESTAL_HALF_XY: float = 0.055
PEDESTAL_HALF_Z: float = 0.18

SIDE_COLORS = {
    "left": (0.16, 0.72, 0.96, 1.0),
    "right": (0.98, 0.42, 0.18, 1.0),
}


def _configure_arm_spec(arm_spec: mj.MjSpec, side: str) -> None:
    """配置单臂重力和夹爪物理碰撞指垫。"""
    arm_spec.body("base_link").pos = [0.0, 0.0, 0.0]

    for body in arm_spec.bodies:
        if body.joints:
            body.gravcomp = 1

    # 末端 TCP 站点
    j7 = arm_spec.body("joint7")
    j7.add_site(
        name="gripper_tip",
        pos=FINGERTIP_OFFSET.tolist(),
        size=[0.004, 0.0, 0.0],
        rgba=SIDE_COLORS[side],
    )

    # 固定指垫（位于 joint7 局部坐标系）
    j7.add_geom(
        name="pad_fixed",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.122, -0.091, 0.015],
        size=[0.020, 0.004, 0.014],
        rgba=[0.20, 0.22, 0.26, 0.85],
        contype=1,
        conaffinity=3,
        condim=4,
        friction=[1.4, 0.015, 0.001],
        solref=[0.008, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        group=2,
    )

    # 活动指垫（位于 joint8 局部坐标系）
    j8 = arm_spec.body("joint8")
    j8.add_geom(
        name="pad_moving",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.055, -0.048, -0.039],
        size=[0.020, 0.004, 0.014],
        rgba=[0.20, 0.22, 0.26, 0.85],
        contype=1,
        conaffinity=3,
        condim=4,
        friction=[1.4, 0.015, 0.001],
        solref=[0.008, 1.0],
        solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        group=2,
    )

    # 为小臂和手腕增加简化防碰胶囊，避免穿桌或双臂互穿（contype=4 仅与环境 contype=2 碰撞，避免相邻连杆自碰）
    arm_spec.body("joint4").add_geom(
        name="forearm_col",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.085, 0.0, 0.02],
        size=[0.024, 0.0, 0.0],
        contype=4,
        conaffinity=2,
        group=3,
        rgba=[0.5, 0.5, 0.5, 0.3],
    )
    arm_spec.body("joint6").add_geom(
        name="wrist_col",
        type=mj.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.105, 0.0, 0.02],
        size=[0.018, 0.0, 0.0],
        contype=4,
        conaffinity=2,
        group=3,
        rgba=[0.5, 0.5, 0.5, 0.3],
    )
    # 夹爪底座/双电机外壳简化防碰盒（x<=0.089m，避免手爪外壳横穿支撑台且不遮挡前端指垫）
    j7.add_geom(
        name="gripper_base_col",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.055, -0.030, 0.025],
        size=[0.034, 0.042, 0.045],
        contype=4,
        conaffinity=2,
        solref=[0.004, 1.0],
        solimp=[0.98, 0.995, 0.0005, 0.5, 2.0],
        group=3,
        rgba=[0.5, 0.5, 0.5, 0.3],
    )

    # 增强夹爪伺服保持力，确保抓取 60g 方块时稳定不打滑
    for act in arm_spec.actuators:
        if act.name == "joint8_pos":
            act.gainprm[0] = 8.0
            act.biasprm[1] = -8.0
            act.biasprm[2] = -0.6
            act.forcerange = [-8.0, 8.0]


def build_dual_arm_grasp_spec(
    upper_body_xml: Path = UPPER_BODY_XML,
    arm_xml: Path = ARM_GRIPPER_XML,
) -> mj.MjSpec:
    """构建双臂可变高度支撑面抓取场景的 MjSpec。"""
    spec = mj.MjSpec.from_file(str(upper_body_xml))
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.iterations = 40
    spec.option.ls_iterations = 20

    # 1. 挂载左右双臂
    for group_idx, side in enumerate(SIDES, start=1):
        arm_spec = mj.MjSpec.from_file(str(arm_xml))
        _configure_arm_spec(arm_spec, side)
        for act in arm_spec.actuators:
            act.group = group_idx
        mount = spec.frame(f"{side}_mount")
        spec.attach(arm_spec, prefix=f"{side}_", frame=mount)

    # 2. 主工作台（台面 z = 0.32 m）
    table = spec.worldbody.add_body(name="worktable", pos=[0.36, 0.0, 0.16])
    table.add_geom(
        name="worktable_top",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.14],
        size=[0.24, 0.48, 0.02],
        rgba=[0.25, 0.28, 0.33, 1.0],
        contype=2,
        conaffinity=3,
        condim=4,
        friction=[0.9, 0.01, 0.001],
        solref=[0.004, 1.0],
        solimp=[0.98, 0.995, 0.0005, 0.5, 2.0],
    )
    table.add_geom(
        name="worktable_base",
        type=mj.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -0.02],
        size=[0.18, 0.36, 0.14],
        rgba=[0.18, 0.20, 0.24, 1.0],
        contype=0,
        conaffinity=0,
    )

    # 3. 左右可变高度支撑台（mocap 控制支撑面高度）与自由待抓方块
    init_xy = {"left": (0.33, 0.20), "right": (0.33, -0.20)}
    init_surface_z = 0.42
    for side in SIDES:
        px, py = init_xy[side]
        ped = spec.worldbody.add_body(
            name=f"{side}_pedestal",
            pos=[px, py, init_surface_z - PEDESTAL_HALF_Z],
            mocap=True,
        )
        ped.add_geom(
            name=f"{side}_pedestal_geom",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[PEDESTAL_HALF_XY, PEDESTAL_HALF_XY, PEDESTAL_HALF_Z],
            rgba=[0.34, 0.38, 0.44, 1.0],
            contype=2,
            conaffinity=3,
            condim=4,
            friction=[1.0, 0.01, 0.001],
            solref=[0.004, 1.0],
            solimp=[0.98, 0.995, 0.0005, 0.5, 2.0],
        )

        cube = spec.worldbody.add_body(
            name=f"{side}_object",
            pos=[px, py, init_surface_z + CUBE_HALF_SIZE + 0.001],
        )
        cube.add_freejoint(name=f"{side}_object_free")
        cube.add_geom(
            name=f"{side}_object_geom",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[CUBE_HALF_SIZE, CUBE_HALF_SIZE, CUBE_HALF_SIZE],
            mass=0.06,
            rgba=SIDE_COLORS[side],
            contype=2,
            conaffinity=3,
            condim=4,
            friction=[1.2, 0.015, 0.001],
            solref=[0.008, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )

    return spec


def build_dual_arm_grasp_model() -> Tuple[mj.MjModel, mj.MjData]:
    """编译并返回双臂抓取场景的 `(MjModel, MjData)`。"""
    spec = build_dual_arm_grasp_spec()
    model = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data
