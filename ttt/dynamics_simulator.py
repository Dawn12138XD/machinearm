#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂刚体动力学建模与阶梯 PD 闭环控制自动执行模块
==================================================================
运行环境：Anaconda t88 (MuJoCo 3.4.0)
核心功能：
  1. 刚体动力学物理建模 (Rigid-body Dynamics & Implicitfast Solver)
  2. 阶梯刚度/阻尼 PD 闭环控制律 (Staged PD Closed-loop Servo Control)
  3. 收到关节角度改变指令后自动执行与闭环跟踪机制 (Automatic Command Execution)
  4. 空间目标小球位置动态控制与双向同步 (Target Sphere 3D Position Manipulation)
  5. 多模式动力学响应 (Manual / Sine / Zero-G Gravity Compensation)
  6. 3D 视窗鼠标交互外力扰动自适应响应 (Perturbation Compliance)
"""

import os
import sys
import time
import threading
from typing import Callable, Optional, Tuple, List
import numpy as np

if __package__:
    from .arm4_models import VARIANTS, arm4_path, tcp_position, tcp_site
else:
    from arm4_models import VARIANTS, arm4_path, tcp_position, tcp_site
import mujoco
import mujoco.viewer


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
        key_callback: Optional[Callable[[int], None]] = None,
    ):
        """
        :param scene_path: scene.xml 场景文件绝对或相对路径
        :param model_name: 机械臂主模型代号 (默认 arm4)
        :param key_callback: MuJoCo 3D 视窗键盘按键响应回调函数
        """
        self.model_name = model_name
        self.scene_path = self._resolve_scene_path(scene_path, model_name)
        self.key_callback = key_callback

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

        # 轨迹自动执行调度器状态
        self._trajectory_cancel_event = threading.Event()
        self._trajectory_thread: Optional[threading.Thread] = None
        self._is_trajectory_busy = False

        # 视窗引用
        self.viewer_handle: Optional[mujoco.viewer.Handle] = None

    def end_effector_position(self):
        return tcp_position(self.data, self.ee_body_id, self.ee_site_id)

    @staticmethod
    def _resolve_scene_path(scene_path: Optional[str], model_name: str) -> str:
        if scene_path is not None:
            if not os.path.isfile(scene_path):
                raise FileNotFoundError(scene_path)
            return os.path.abspath(scene_path)
        if model_name in VARIANTS:
            path = arm4_path(model_name)
            if not path.is_file():
                raise FileNotFoundError(path)
            return str(path)
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.abspath(os.path.join(cur_dir, "..", "models", model_name, "scene.xml"))
        if not os.path.exists(path):
            raise FileNotFoundError(f"未找到机械臂场景文件: {path}")
        return path

    # --------------------------------------------------------------------------
    # 收到关节角度改变指令后自动执行接口 (Command Execution APIs)
    # --------------------------------------------------------------------------
    def set_target_joint_deg(self, joint_idx: int, deg: float):
        """
        [单关节目标改变指令]：设置单个关节的目标角度 (deg)。
        自动做限位约束截断，后台 PD 控制器在下一仿真步自动执行跟踪。
        """
        if not (0 <= joint_idx < self.nu):
            return
        clamped_deg = float(np.clip(deg, self.q_min_deg[joint_idx], self.q_max_deg[joint_idx]))
        with self.lock:
            self.target_deg[joint_idx] = clamped_deg

    def step_target_joint_deg(self, joint_idx: int, delta_deg: float):
        """
        [单关节增量微调指令]：基于当前目标角度施加微调步长 (deg)。
        自动做限位截断并在后台自动执行跟踪。
        """
        if not (0 <= joint_idx < self.nu):
            return
        with self.lock:
            cur = self.target_deg[joint_idx]
            new_val = float(np.clip(cur + delta_deg, self.q_min_deg[joint_idx], self.q_max_deg[joint_idx]))
            self.target_deg[joint_idx] = new_val

    def set_target_joints_deg(self, degs: np.ndarray):
        """
        [多关节目标批量改变指令]：设置全部关节的目标角度 (deg)。
        全流程限位截断，后台 PD 驱动器实时自动跟踪。
        """
        arr = np.asarray(degs, dtype=np.float64)
        if len(arr) != self.nu:
            raise ValueError(f"关节维度不匹配: 期望 {self.nu}，实际传入 {len(arr)}")
        clamped = np.clip(arr, self.q_min_deg, self.q_max_deg)
        with self.lock:
            self.target_deg[:] = clamped

    def execute_trajectory_stream(
        self,
        trajectory_deg: np.ndarray,
        dt: float = 0.02,
        on_step: Optional[Callable[[np.ndarray], None]] = None,
        on_finished: Optional[Callable[[], None]] = None,
    ):
        """
        [平滑轨迹流自动执行指令]：
        接收规划好的五次多项式平滑轨迹数组 (N, nu)，在独立后台线程中流式自动推演执行，
        每个时间步自动将轨迹点下发至 PD 驱动器，并支持每步外部回调与完成回调。
        """
        self.stop_trajectory_execution()  # 中断任何此前正在进行的轨迹流

        self._trajectory_cancel_event.clear()
        self._is_trajectory_busy = True

        def worker():
            try:
                for step_deg in trajectory_deg:
                    if self._trajectory_cancel_event.is_set() or not self.is_running:
                        break
                    # 自动安全截断并下发目标角度指令
                    clamped_step = np.clip(step_deg, self.q_min_deg, self.q_max_deg)
                    with self.lock:
                        self.target_deg[:] = clamped_step

                    if on_step is not None:
                        try:
                            on_step(np.copy(clamped_step))
                        except Exception:
                            pass
                    time.sleep(dt)
            finally:
                self._is_trajectory_busy = False
                if on_finished is not None:
                    try:
                        on_finished()
                    except Exception:
                        pass

        self._trajectory_thread = threading.Thread(target=worker, daemon=True)
        self._trajectory_thread.start()

    def stop_trajectory_execution(self):
        """中断当前正在执行的平滑轨迹流"""
        self._trajectory_cancel_event.set()
        if self._trajectory_thread and self._trajectory_thread.is_alive():
            self._trajectory_thread.join(timeout=0.1)

    def is_trajectory_busy(self) -> bool:
        """查询当前是否有轨迹正在自动流式执行"""
        return self._is_trajectory_busy

    # --------------------------------------------------------------------------
    # 空间目标小球位置动态控制接口 (Target Sphere 3D Position Manipulation)
    # --------------------------------------------------------------------------
    def set_target_position(self, pos: np.ndarray):
        """
        设置空间目标小球的世界坐标 [x, y, z] (米)。
        安全约束：X [-0.8, 0.8], Y [-0.8, 0.8], Z [0.05, 1.10]。
        同步更新 MuJoCo 模型几何体位置与测距基准。
        """
        arr = np.asarray(pos, dtype=np.float64)
        clamped_pos = np.array([
            float(np.clip(arr[0], -0.80, 0.80)),
            float(np.clip(arr[1], -0.80, 0.80)),
            float(np.clip(arr[2], 0.05, 1.10)),
        ], dtype=np.float64)

        with self.lock:
            self.target_pos[:] = clamped_pos
            if self.target_body_id >= 0:
                self.model.body("target_point").pos[:] = clamped_pos

    def step_target_position(self, axis: int, delta: float):
        """
        增量调整空间目标小球坐标 (axis: 0->X, 1->Y, 2->Z)，单位为米。
        """
        if axis not in (0, 1, 2):
            return
        with self.lock:
            new_pos = np.copy(self.target_pos)
            new_pos[axis] += delta
            new_pos[0] = np.clip(new_pos[0], -0.80, 0.80)
            new_pos[1] = np.clip(new_pos[1], -0.80, 0.80)
            new_pos[2] = np.clip(new_pos[2], 0.05, 1.10)
            self.target_pos[:] = new_pos
            if self.target_body_id >= 0:
                self.model.body("target_point").pos[:] = new_pos

    def reset_target_position(self):
        """一键复位目标小球到标准前伸初始坐标 [0.35, 0.00, 0.55]"""
        self.set_target_position(self.DEFAULT_TARGET_POS)

    def randomize_target_position(self):
        """在机械臂前向灵巧工作空间内随机重置目标红球坐标 (工作空间泛化测试)"""
        r = float(np.random.uniform(0.28, 0.45))
        yaw = float(np.deg2rad(np.random.uniform(-45.0, 45.0)))
        new_x = float(r * np.cos(yaw))
        new_y = float(r * np.sin(yaw))
        new_z = float(np.random.uniform(0.38, 0.65))
        self.set_target_position(np.array([new_x, new_y, new_z]))

    # --------------------------------------------------------------------------
    # 控制模式与仿真运行状态切换
    # --------------------------------------------------------------------------
    def set_mode(self, mode: str):
        """切换控制模式：'manual' (手动/轨迹跟踪), 'sine' (自动正弦), 'zero_g' (失重漂浮)"""
        if mode in ["manual", "sine", "zero_g"]:
            with self.lock:
                self.mode = mode

    def toggle_pause(self):
        """暂停/恢复仿真推进"""
        with self.lock:
            self.paused = not self.paused

    # --------------------------------------------------------------------------
    # 传感器与状态读取接口
    # --------------------------------------------------------------------------
    def get_ee_position(self) -> np.ndarray:
        """获取末端执行器当前空间世界坐标 (x, y, z)"""
        with self.lock:
            return np.copy(self.ee_pos)

    def get_target_position(self) -> np.ndarray:
        """获取空间目标小球的世界坐标 (x, y, z)"""
        with self.lock:
            return np.copy(self.target_pos)

    def get_ee_distance(self) -> float:
        """获取末端执行器距离目标小球的欧式几何距离 (米)"""
        with self.lock:
            return float(self.ee_dist)

    def get_actual_joint_positions_deg(self) -> np.ndarray:
        """获取机械臂各关节当前实际测量角度 (度)"""
        with self.lock:
            return np.copy(self.actual_deg)

    def get_target_joint_positions_deg(self) -> np.ndarray:
        """获取机械臂各关节当前设定的目标角度 (度)"""
        with self.lock:
            return np.copy(self.target_deg)

    # --------------------------------------------------------------------------
    # 核心动力学推演与 PD 伺服循环 (500 Hz)
    # --------------------------------------------------------------------------
    def run_simulation_loop(self):
        """
        物理仿真与视窗渲染主循环：
        1. 启动 passive viewer 3D 可视化视窗；
        2. 注入外部拖拽外力 (Perturbation)；
        3. 根据当前控制模式自动将目标指令输入闭环 PD 驱动器；
        4. 推进 MuJoCo 刚体动力学步进 (mj_step, 500 Hz)；
        5. 毫秒级计算末端空间几何测距并同步状态。
        """
        launch_kwargs = {"key_callback": self.key_callback} if self.key_callback else {}
        with mujoco.viewer.launch_passive(self.model, self.data, **launch_kwargs) as viewer:
            self.viewer_handle = viewer

            # 3D 视窗提示文本
            viewer.set_texts([
                (
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    f"[Model: {self.model_name}] Dynamics & Automatic PD Servo Active",
                    "Target Ball Controls: Manipulate via 2D GUI buttons (X/Y/Z +/-)\n"
                    "Mouse Drag: Double-click body link -> Ctrl + Right-drag to pull",
                )
            ])

            while self.is_running and viewer.is_running():
                step_start = time.time()

                if not self.paused:
                    # 1. 注入鼠标拖拽物理扰动外力
                    with viewer.lock():
                        mujoco.mjv_applyPerturbPose(self.model, self.data, viewer.perturb, 0)
                        mujoco.mjv_applyPerturbForce(self.model, self.data, viewer.perturb)

                    is_dragging = (viewer.perturb.active != 0)

                    # 若在 3D 视窗中直接右键拖动目标小球，实时同步其世界坐标
                    if is_dragging and self.target_body_id >= 0 and viewer.perturb.select == self.target_body_id:
                        dragged_p = np.copy(self.data.xpos[self.target_body_id])
                        with self.lock:
                            self.target_pos[:] = dragged_p
                            self.model.body("target_point").pos[:] = dragged_p

                    # 2. 动力学控制模式分支与 PD 伺服输入执行
                    with self.lock:
                        curr_qpos = self.data.qpos[:self.nu]
                        self.actual_deg[:] = np.rad2deg(curr_qpos)

                        if self.mode == "sine":
                            sim_t = self.data.time
                            self.data.qfrc_applied[:] = 0.0
                            for i in range(self.nu):
                                min_d, max_d = self.q_min_deg[i], self.q_max_deg[i]
                                amp = min(35.0, (max_d - min_d) * 0.45)
                                deg_val = float(np.clip(amp * np.sin(1.2 * sim_t + i * 0.5), min_d, max_d))
                                self.target_deg[i] = deg_val
                                self.data.ctrl[i] = np.deg2rad(deg_val)

                        elif self.mode == "zero_g":
                            # 全重力前馈补偿失重模式: tau_applied = qfrc_bias
                            self.data.qfrc_applied[:] = self.data.qfrc_bias[:]
                            self.data.ctrl[:] = curr_qpos
                            self.target_deg[:] = np.rad2deg(curr_qpos)

                        else:  # "manual" 模式 (正常收到角度指令后自动闭环执行)
                            if is_dragging and viewer.perturb.select != self.target_body_id:
                                # 受到外部鼠标强力拖拽连杆：顺应外力并回写当前位姿
                                self.data.qfrc_applied[:] = self.data.qfrc_bias[:]
                                self.data.ctrl[:] = curr_qpos
                                self.target_deg[:] = np.rad2deg(curr_qpos)
                            else:
                                # 正常受控态：将 target_deg 自动输入 PD 位置伺服驱动器
                                self.data.qfrc_applied[:] = 0.0
                                for i in range(self.nu):
                                    self.data.ctrl[i] = np.deg2rad(self.target_deg[i])

                    # 3. 推进刚体动力学微分方程数值积分 (implicitfast, 0.002s)
                    mujoco.mj_step(self.model, self.data)

                    # 4. 实时解算末端几何空间坐标与欧式距离
                    curr_ee_pos = self.end_effector_position().copy()
                    curr_dist = float(np.linalg.norm(curr_ee_pos - self.target_pos))
                    with self.lock:
                        self.ee_pos[:] = curr_ee_pos
                        self.ee_dist = curr_dist

                else:
                    with viewer.lock():
                        mujoco.mj_forward(self.model, self.data)

                viewer.sync()

                # 保持仿真时间同步 (500 Hz)
                elapsed = time.time() - step_start
                dt_sleep = self.model.opt.timestep - elapsed
                if dt_sleep > 0:
                    time.sleep(dt_sleep)

        self.is_running = False

    def start_in_thread(self) -> threading.Thread:
        """在后台守护线程中启动刚体动力学仿真器"""
        th = threading.Thread(target=self.run_simulation_loop, daemon=True)
        th.start()
        return th

    def stop(self):
        """安全停止仿真循环与视窗"""
        self.is_running = False
        self.stop_trajectory_execution()
        if self.viewer_handle:
            try:
                self.viewer_handle.close()
            except Exception:
                pass


    # --------------------------------------------------------------------------
    # 高速无头仿真与强化学习通用接口 (Headless RL Execution APIs)
    # --------------------------------------------------------------------------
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
