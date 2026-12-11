"""Migrated arm4 headless MuJoCo physics used by PPO and SAC training."""
import os
import threading
from typing import Optional

import mujoco
import numpy as np

from .arm4_models import VARIANTS, arm4_path, tcp_position, tcp_site


class DynamicsSimulator:
    """
    MuJoCo 机械臂刚体动力学仿真器与 PD 伺服自动执行引擎
    负责物理世界推进、动力学微分方程求解、外力干扰响应及指令自动执行。
    """

    DEFAULT_TARGET_POS = np.array([0.35, 0.0, 0.55], dtype=np.float64)

    def __init__(
        self,
        scene_path: Optional[str] = None,
        model_name: str = "arm4",
    ):
        """
        :param scene_path: scene.xml 场景文件绝对或相对路径
        :param model_name: 机械臂主模型代号 (默认 arm4)
        """
        self.model_name = model_name
        self.scene_path = self._resolve_scene_path(scene_path, model_name)

        # 1. 载入 MuJoCo 动力学模型与数据上下文
        self.model = mujoco.MjModel.from_xml_path(self.scene_path)
        self.data = mujoco.MjData(self.model)
        self.ee_site_id = tcp_site(self.model)
        self.nu = self.model.nu  # 驱动自由度 (7)

        # 2. 读取各关节物理硬限位 (度与弧度)
        self.q_min_rad = np.array([self.model.joint(i).range[0] for i in range(self.nu)], dtype=np.float64)
        self.q_max_rad = np.array([self.model.joint(i).range[1] for i in range(self.nu)], dtype=np.float64)
        self.q_min_deg = np.rad2deg(self.q_min_rad)
        self.q_max_deg = np.rad2deg(self.q_max_rad)

        # 3. 解析末端执行器 (joint7) 与空间目标参考点
        try:
            self.ee_body_id = self.model.body("joint7").id
        except Exception:
            self.ee_body_id = self.model.nbody - 1

        try:
            self.target_body_id = self.model.body("target_point").id
            self.target_pos = np.copy(self.model.body("target_point").pos)
        except Exception:
            self.target_body_id = -1
            self.target_pos = np.copy(self.DEFAULT_TARGET_POS)

        # 4. 内部控制与执行状态 (线程安全)
        self.lock = threading.Lock()
        self.target_deg = np.zeros(self.nu, dtype=np.float64)   # 当前各关节目标指令角度 (度)
        self.actual_deg = np.zeros(self.nu, dtype=np.float64)   # 当前各关节实际测量角度 (度)
        self.mode = "manual"                                    # 运行模式: manual / sine / zero_g
        self.is_running = True
        self.paused = False

        # 末端几何空间状态
        self.ee_pos = np.zeros(3, dtype=np.float64)             # 末端执行器三维空间坐标 (米)
        self.ee_dist = 0.0                                     # 距固定目标小球欧式距离 (米)


    def end_effector_position(self):
        return tcp_position(self.data, self.ee_body_id, self.ee_site_id)

    @staticmethod
    def _resolve_scene_path(scene_path: Optional[str], model_name: str) -> str:
        if scene_path is not None:
            if not os.path.isfile(scene_path):
                raise FileNotFoundError(scene_path)
            return os.path.abspath(scene_path)
        if model_name not in VARIANTS:
            raise ValueError(f"Unknown arm4 variant {model_name}")
        return str(arm4_path(model_name))


    def reset_headless(
        self,
        initial_qpos_rad: Optional[np.ndarray] = None,
        target_pos: Optional[np.ndarray] = None,
    ):
        """
        [无头快速重置接口]：重置物理数据上下文并同步设置目标小球。
        供强化学习训练高频极速 reset 调用，免除 3D 渲染开销。
        """
        mujoco.mj_resetData(self.model, self.data)
        if initial_qpos_rad is not None:
            self.data.qpos[:self.nu] = np.clip(initial_qpos_rad, self.q_min_rad, self.q_max_rad)
        else:
            self.data.qpos[:self.nu] = 0.0
        self.data.qvel[:self.nu] = 0.0
        self.data.qacc[:self.nu] = 0.0
        self.data.ctrl[:self.nu] = self.data.qpos[:self.nu]

        with self.lock:
            self.target_deg[:] = np.rad2deg(self.data.qpos[:self.nu])
            self.actual_deg[:] = self.target_deg[:]

            if target_pos is not None:
                self.target_pos[:] = np.copy(target_pos)
                if self.target_body_id >= 0:
                    self.model.body("target_point").pos[:] = target_pos

        mujoco.mj_forward(self.model, self.data)
        curr_ee_pos = self.end_effector_position().copy()
        with self.lock:
            self.ee_pos[:] = curr_ee_pos
            self.ee_dist = float(np.linalg.norm(curr_ee_pos - self.target_pos))

    def step_headless(self, target_deg: np.ndarray, n_substeps: int = 10):
        """
        [无头多步子积分推进接口]：输入目标角度 (度)，执行 n_substeps 次 500Hz 隐式欧拉刚体积分。
        底层自动接入阶梯 PD 控制器闭环，单步执行效率极高。
        """
        clamped_deg = np.clip(target_deg, self.q_min_deg, self.q_max_deg)
        target_rad = np.deg2rad(clamped_deg)

        with self.lock:
            self.target_deg[:] = clamped_deg
            self.data.ctrl[:self.nu] = target_rad
            self.data.qfrc_applied[:self.nu] = 0.0

        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)

        curr_qpos = self.data.qpos[:self.nu]
        curr_ee_pos = self.end_effector_position().copy()
        with self.lock:
            self.actual_deg[:] = np.rad2deg(curr_qpos)
            self.ee_pos[:] = curr_ee_pos
            self.ee_dist = float(np.linalg.norm(curr_ee_pos - self.target_pos))
