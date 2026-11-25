# -*- coding: utf-8 -*-
"""
MuJoCo 7-DOF 机械臂强化学习交互环境 (Arm4 MuJoCo Gymnasium Environment)
================================================================================
【一、系统架构与数据流逻辑 (Architecture & Pipeline)】

       [空间目标采样 (Curriculum Stage 1~3)] ─────► [马尔可夫完备状态 S_t (31/36维)]
                                                                   │
                                                                   ▼
       [MuJoCo 500Hz 隐式物理积分 (10子步)] ◄──── [增量动作 q_cmd = q + Δq] ◄── [PPO 策略推理 a_t]
                    │
                    ▼
       [多尺度复合引力势阱 + 近场主动制动 + 阶梯悬停强励] ─────► [即时奖励 r_t 与达标判定 (terminated)]

================================================================================
【二、核心超参数全局速查表 (Hyperparameter Master Index)】
* 请在此处一站式查找、阅读与定位环境内所有物理与奖励控制超参数！*

┌──────────────────────┬────────────┬────────────────┬─────────────────────────┬──────────────────────────────────────────┐
│ 参数变量名           │ 默认基准值 │ 推荐微调区间   │ 所在代码/类位置         │ 物理意义与调优影响                       │
├──────────────────────┼────────────┼────────────────┼─────────────────────────┼──────────────────────────────────────────┤
│ max_episode_steps    │ 200 步     │ 150 ~ 300 步   │ ArmEnv.__init__         │ 单回合交互最大决策步数 (200步对应 4.0s)  │
│ substeps             │ 10 步      │ 5 ~ 20 步      │ ArmEnv.__init__         │ 单步决策包含的物理积分步数 (50Hz决策频宽)│
│ delta_q_max          │ 0.05 rad   │ 0.03 ~ 0.08 rad│ ArmEnv.__init__         │ 关节单步最大运动弧度限制 (0.05rad≈2.86°) │
│ qvel_max             │ 2.0 rad/s  │ 1.5 ~ 3.0 rad/s│ ArmEnv.__init__         │ 关节角速度归一化截断基准值               │
│ sigma_mid (中程势阱) │ 0.08 m     │ 0.06 ~ 0.10 m  │ ArmEnv.step (奖励求解)  │ 8cm 中尺度高斯引力核半径 (兼顾中程向心)  │
│ sigma_fine (微观势阱)│ 0.035 m    │ 0.03 ~ 0.045 m │ ArmEnv.step (奖励求解)  │ 35mm 终端高精深水势阱 (消除40~80mm平原)  │
│ brake_radius (制动区)│ 0.08 m     │ 0.06 ~ 0.10 m  │ ArmEnv.step (奖励求解)  │ 近场制动触发距离阈值 (小于该值激活阻尼)  │
│ brake_coef (制动阻尼)│ 0.25       │ 0.15 ~ 0.40    │ ArmEnv.step (奖励求解)  │ 近场角速度平方阻尼惩罚权重 (根除甩飞)    │
│ success_bound        │ 0.015 m    │ 0.01 ~ 0.02 m  │ ArmEnv.step (奖励求解)  │ 主任务达标公差带半径 (15mm 工业高精要求) │
│ success_streak_th    │ 8 步       │ 5 ~ 12 步      │ ArmEnv.step (终止判定)  │ 连续稳定驻留达标步数 (8步对应 0.16s 稳态)│
│ terminal_bonus       │ 30.0       │ 20.0 ~ 50.0    │ ArmEnv.step (奖励求解)  │ 稳定悬停达标早停大额成就奖励 (锁定胜果)  │
│ limit_threshold      │ 0.92       │ 0.90 ~ 0.95    │ ArmEnv.step (奖励求解)  │ 关节行程软限位激活阈值 (放宽边缘死区)    │
│ limit_coef           │ 0.8        │ 0.5 ~ 1.5      │ ArmEnv.step (奖励求解)  │ 软限位二次斥力惩罚系数                   │
└──────────────────────┴────────────┴────────────────┴─────────────────────────┴──────────────────────────────────────────┘

================================================================================
【三、核心类职责速览 (Class Catalog)】
  * `ArmEnv`: 封装 MuJoCo 动力学与运动学系统的标准 Gymnasium 强化学习环境
================================================================================
"""

import os
import sys
import math
from typing import Optional, Tuple, Dict, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# 引入已建好的核心动力学仿真模块 (拒绝重复造轮子)
TTT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TTT_DIR not in sys.path:
    sys.path.insert(0, TTT_DIR)

from dynamics_simulator import DynamicsSimulator
from trajectory_controller import TrajectoryController
import mujoco


DEFAULT_DELTA_COEF = 0.20
# Fixed training goals in world coordinates (m). Goal 1 is the historical local seed-0 point.
FIXED_TRAINING_GOALS = (
    (0.011726928, -0.035017288, 0.915829176),
    (0.055, -0.029, 0.900),
    (-0.043, -0.029, 0.900),
    (0.006, 0.020, 0.900),
    (0.006, -0.078, 0.900),
)
QVEL_SCALE = 2.0


def action_reward_terms(action, last_action, qvel, qvel_scale, *, delta_coef=DEFAULT_DELTA_COEF):
    """Return the action difference, joint speed and action magnitude penalties."""
    delta_action = action - last_action
    r_delta = -delta_coef * float(np.sum(delta_action ** 2))
    r_speed = -0.05 * float(np.sum((qvel / qvel_scale) ** 2))
    r_action = -0.01 * float(np.sum(action ** 2))
    return r_delta, r_speed, r_action


def compute_reward_terms(
    *, dist, qvel, qpos_norm, theta_err, pose_mode, terminated,
    action, last_action, qvel_scale, delta_coef,
):
    """Compute PPO reward from a single transition without updating state."""
    # 4.1 宏观与中程几何距离引导 (线性负牵引 + 8cm 中尺度高斯核)
    sigma_mid = 0.08  # 8cm 中尺度引力势阱
    r_dist = - 1.5 * dist + 3.0 * math.exp(- (dist ** 2) / (2.0 * (sigma_mid ** 2)))

    # 4.2 终端高精深水区吸引核 (拓宽至 3.5cm，彻底填补 40~80mm 奖励平原，形成平滑向心坡度)
    sigma_fine = 0.035  # 3.5cm 微观高精度势阱
    r_terminal_well = 6.0 * math.exp(- (dist ** 2) / (2.0 * (sigma_fine ** 2)))

    # 4.3 近场主动动力学制动惩罚 (离目标越近越严厉惩罚高速运动，强迫机械臂制动减速，根除 Flyby/Overshoot 甩飞)
    r_brake = 0.0
    if dist < 0.08:
        brake_weight = (1.0 - dist / 0.08)
        r_brake = - 0.25 * brake_weight * float(np.sum((qvel / qvel_scale) ** 2))

    r_success = (
        2.0 * (dist < 0.040) + 3.0 * (dist < 0.025)
        + 5.0 * (dist < 0.015) + 10.0 * (dist < 0.010)
    )

    r_delta, r_speed, r_energy = action_reward_terms(
        action, last_action, qvel, qvel_scale, delta_coef=delta_coef,
    )
    r_smooth = r_delta + r_speed

    # 4.7 软限位势能屏障惩罚 (放宽至 92% 行程，适度弱化边缘阻抗斥力)
    limit_violations = np.maximum(0.0, np.abs(qpos_norm) - 0.92)
    r_limit = - 0.8 * float(np.sum(limit_violations ** 2))

    r_ori = 0.0
    if pose_mode:
        r_ori = -1.5 * theta_err + 2.0 * math.exp(-(theta_err ** 2) / (2.0 * (0.2 ** 2)))

    r_terminal_bonus = 30.0 if terminated else 0.0
    total_reward = float(
        r_dist + r_terminal_well + r_brake + r_success + r_smooth
        + r_energy + r_limit + r_ori + r_terminal_bonus
    )
    terms = {
        "distance": r_dist,
        "terminal_well": r_terminal_well,
        "near_goal_brake": r_brake,
        "success_bands": r_success,
        "action_delta": r_delta,
        "joint_speed": r_speed,
        "action_magnitude": r_energy,
        "joint_limits": r_limit,
        "orientation": r_ori,
        "terminal_bonus": r_terminal_bonus,
    }
    return total_reward, terms


class ArmEnv(gym.Env):
    """
    基于 MuJoCo 动力学引擎的 7-DOF 机械臂点位/位姿到达强化学习环境
    ----------------------------------------------------------------------------
    【类属性与参数创建/引用清单】
      * self.pose_mode        : [创建] bool, 是否开启 6-DOF 全位姿对齐模式
      * self.render_mode      : [创建] str, 渲染模式 ("human" 弹出 3D 视窗, "none" 高速无头)
      * self.max_episode_steps: [创建] int, 单回合最大允许决策步数 (默认 200)
      * self.substeps         : [创建] int, 单步决策物理子步数 (默认 10 步, 对应 500Hz 物理 10 次迭代)
      * self.delta_q_max      : [创建] float, 单步最大关节运动增量 (弧度)
      * self.simulator        : [创建] DynamicsSimulator 实例, 核心多刚体物理仿真引擎
      * self.controller       : [创建] TrajectoryController 实例, 运动学几何计算库
      * self.model            : [引用] mujoco.MjModel, 动力学模型定义
      * self.data             : [引用] mujoco.MjData, 仿真状态数据上下文
      * self.nu               : [引用] int, 驱动器自由度 (7)
      * self.ee_body_id       : [引用] int, 末端执行器 (joint7) 的刚体 ID
      * self.target_body_id   : [引用] int, 空间目标小球 (target_point) 的刚体 ID
      * self.q_min / q_max    : [引用] np.ndarray, 7 轴物理硬限位下限与上限 (rad)
      * self.q_range          : [创建] np.ndarray, 7 轴运动行程范围
      * self.delta_coef       : [创建] float, 动作差分惩罚权重
      * self.qvel_max         : [创建] float, 最大关节角速度截断 (2.0 rad/s)
      * self.action_space     : [创建] spaces.Box(7,), 归一化动作空间 [-1, 1]
      * self.observation_space: [创建] spaces.Box(31/36,), 马尔可夫完备状态观测空间
      * self.cur_step         : [创建] int, 当前回合内已推进决策步数
      * self.last_action      : [创建] np.ndarray(7,), 上一时刻历史动作缓存
      * self.target_pos       : [创建] np.ndarray(3,), 当前任务目标点三维世界坐标
      * self.target_quat      : [创建] np.ndarray(4,), 当前任务期望姿态四元数
      * self.success_streak   : [创建] int, 连续处于达标公差带内的步数累加计数器
      * self.target_sampling : [创建] str，课程、局部或固定阶段 2 采样
      * self.reward_mode     : [创建] str，复合奖励或负距离基线
      * self.curriculum_stage : [创建] int, 当前课程学习难度阶段 (1: 局域微调, 2: 半球体素, 3: 全域随机)
      * self.min_dist         : [创建] float, 本回合内末端距离目标球的历史最小欧氏间距 (m)
      * self.viewer           : [创建] mujoco.viewer 句柄, 可视化视窗对象
    ----------------------------------------------------------------------------
    """
    metadata = {"render_modes": ["human", "none"], "render_fps": 50}

    def __init__(
        self,
        scene_path: Optional[str] = None,
        model_name: str = "arm4",
        pose_mode: bool = False,
        render_mode: str = "none",
        max_episode_steps: int = 200,
        substeps: int = 10,
        delta_q_max: float = 0.05,
        delta_coef: float = DEFAULT_DELTA_COEF,
        target_sampling: str = "curriculum",
        reward_mode: str = "shaped",
        fixed_goal_count: int = 0,
    ):
        super().__init__()
        self.pose_mode = pose_mode
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.substeps = substeps
        self.delta_q_max = delta_q_max
        if not math.isfinite(delta_coef) or delta_coef < 0.0:
            raise ValueError("delta_coef must be finite and nonnegative")
        if not math.isfinite(QVEL_SCALE) or QVEL_SCALE <= 0.0:
            raise ValueError("QVEL_SCALE must be finite and positive")
        self.delta_coef = delta_coef

        # 1. 深度实例化并复用底层动力学引擎与运动学库
        self.simulator = DynamicsSimulator(scene_path=scene_path, model_name=model_name)
        self.controller = TrajectoryController(self.simulator.model)

        self.model = self.simulator.model
        self.data = self.simulator.data
        self.nu = self.controller.nu  # 7-DOF
        self.ee_body_id = self.simulator.ee_body_id
        self.target_body_id = self.simulator.target_body_id

        # 2. 读取关节物理极限
        self.q_min = np.copy(self.simulator.q_min_rad[:self.nu])
        self.q_max = np.copy(self.simulator.q_max_rad[:self.nu])
        self.q_range = self.q_max - self.q_min
        self.q_mid = (self.q_max + self.q_min) / 2.0
        self.qvel_max = QVEL_SCALE  # Joint velocity normalization scale (rad/s)

        # 3. 动作空间定义: 7 个关节的增量式归一化控制指令 [-1.0, +1.0]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.nu,), dtype=np.float32
        )

        # 4. 状态观测空间定义: 31 维 (纯位置) 或 36 维 (全位姿)
        obs_dim = 36 if self.pose_mode else 31
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # 5. 内部状态寄存器
        self.cur_step = 0
        self.last_action = np.zeros(self.nu, dtype=np.float32)
        self.target_pos = np.copy(self.simulator.DEFAULT_TARGET_POS)
        self.target_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # 默认标称姿态四元数
        self.success_streak = 0
        self.target_sampling = target_sampling
        if fixed_goal_count not in range(len(FIXED_TRAINING_GOALS) + 1):
            raise ValueError("fixed_goal_count must be between 0 and 5")
        self.fixed_goal_count = fixed_goal_count  # int, enabled prefix of the fixed world-coordinate goals
        self.reward_mode = reward_mode
        self.curriculum_stage = 2 if target_sampling == "stage2" else 1  # 课程学习阶段: 1, 2, 3
        self.min_dist = float("inf")

        # 6. 3D 渲染器句柄
        self.viewer = None
        if self.render_mode == "human":
            self._init_viewer()

    def _init_viewer(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

    def set_curriculum_stage(self, stage: int):
        """设置课程学习难度阶段 (1: 局部微调, 2: 全局点位, 3: 全域极限)"""
        self.curriculum_stage = max(1, min(3, stage))

    def _sample_target(self) -> Tuple[np.ndarray, np.ndarray]:
        """根据课程学习阶段采样目标位姿点"""
        nominal_ee = np.array([0.006, -0.029, 0.945], dtype=np.float64)

        if self.fixed_goal_count:
            index = self.np_random.integers(self.fixed_goal_count)
            sampled_pos = np.array(FIXED_TRAINING_GOALS[index], dtype=np.float64)
        elif self.target_sampling == "local":
            direction = self.np_random.normal(size=3)
            direction[2] = -abs(direction[2])
            radius = self.np_random.uniform(0.03, 0.05)
            sampled_pos = nominal_ee + radius * direction / np.linalg.norm(direction)
        elif self.curriculum_stage == 1:
            # 阶段 1：末端初始位姿附近的局部工作空间 (半径 <= 15cm)
            offset = self.np_random.uniform(-0.12, 0.12, size=3)
            sampled_pos = nominal_ee + offset
            sampled_pos[2] = np.clip(sampled_pos[2], 0.30, 0.95)
        elif self.curriculum_stage == 2:
            # 阶段 2：机械臂前向半球灵巧工作空间 (正前扇区 120°，消除直接跳入后侧死区与极端奇异点)
            radius = self.np_random.uniform(0.20, 0.40)
            theta = self.np_random.uniform(-np.pi / 3.0, np.pi / 3.0)  # ±60° (正前方 120° 扇面)
            z = self.np_random.uniform(0.40, 0.80)
            sampled_pos = np.array([radius * np.cos(theta), radius * np.sin(theta), z], dtype=np.float64)
        else:
            # 阶段 3：全域全向极值点
            radius = self.np_random.uniform(0.18, 0.48)
            theta = self.np_random.uniform(-np.pi, np.pi)
            z = self.np_random.uniform(0.25, 0.85)
            sampled_pos = np.array([radius * np.cos(theta), radius * np.sin(theta), z], dtype=np.float64)

        # 期望姿态：默认末端工具对准地面 (w, x, y, z)
        sampled_quat = np.array([0.0, 0.7071, 0.7071, 0.0], dtype=np.float64)
        return sampled_pos, sampled_quat

    def _get_obs(self) -> np.ndarray:
        """打包并归一化 31 维 / 36 维马尔可夫完备状态向量"""
        # 1. 关节位置归一化 [-1.0, 1.0] (7 维)
        qpos = self.data.qpos[:self.nu]
        q_norm = 2.0 * (qpos - self.q_min) / (self.q_range + 1e-8) - 1.0

        # 2. 关节速度限幅归一化 [-1.0, 1.0] (7 维)
        qvel = self.data.qvel[:self.nu]
        qvel_norm = np.clip(qvel / self.qvel_max, -1.0, 1.0)

        # 3. 末端实际三维世界坐标与目标小球坐标 (各 3 维)
        ee_pos = np.copy(self.simulator.end_effector_position())
        target_pos = np.copy(self.target_pos)

        # 4. 末端相对误差与标量几何间距 (3 维 + 1 维)
        delta_p = target_pos - ee_pos
        dist = np.linalg.norm(delta_p)

        # 基础 31 维特征向量
        obs_list = [
            q_norm.astype(np.float32),
            qvel_norm.astype(np.float32),
            ee_pos.astype(np.float32),
            target_pos.astype(np.float32),
            delta_p.astype(np.float32),
            np.array([dist], dtype=np.float32),
            self.last_action.astype(np.float32),
        ]

        if self.pose_mode:
            # 姿态扩展：末端四元数(4) 与 空间测地角误差(1) -> 36 维
            ee_quat = np.copy(self.data.xquat[self.ee_body_id])
            dot_quat = np.abs(np.clip(np.dot(ee_quat, self.target_quat), -1.0, 1.0))
            theta_err = 2.0 * math.acos(dot_quat)
            obs_list.insert(6, ee_quat.astype(np.float32))
            obs_list.insert(7, np.array([theta_err], dtype=np.float32))

        return np.concatenate(obs_list)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self.cur_step = 0
        self.success_streak = 0
        self.last_action.fill(0.0)

        # 1. 采样目标点位
        self.target_pos, self.target_quat = self._sample_target()

        # 2. 初始姿态设定 (阶段 3 加入微随机扰动)
        if self.curriculum_stage == 3:
            init_q = self.np_random.uniform(-0.15, 0.15, size=self.nu)
        else:
            init_q = np.zeros(self.nu, dtype=np.float64)

        # 3. 极速无头重置物理上下文 (复用 DynamicsSimulator)
        initial_qpos = self.model.qpos0[:self.simulator.nu].copy()
        initial_qpos[:self.nu] = init_q
        self.simulator.reset_headless(initial_qpos_rad=initial_qpos, target_pos=self.target_pos)

        obs = self._get_obs()
        init_dist = float(self.simulator.ee_dist)
        self.min_dist = init_dist

        info = {
            "distance": init_dist,
            "dist_mm": init_dist * 1000.0,
            "min_dist_mm": init_dist * 1000.0,
            "stage": self.curriculum_stage,
            "success": False,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.cur_step += 1
        action = np.clip(action, -1.0, 1.0).astype(np.float64)

        # 1. 解耦执行：计算下一拍目标增量关节角 q_cmd = q_current + Δq
        curr_q = self.data.qpos[:self.nu]
        delta_q = action * self.delta_q_max
        target_q = np.clip(curr_q + delta_q, self.q_min, self.q_max)

        # 2. 底层无头物理子步推进 (复用 DynamicsSimulator，执行 10 次 500Hz 隐式快速积分)
        servo_target = self.model.qpos0[:self.simulator.nu].copy()
        servo_target[:self.nu] = target_q
        self.simulator.step_headless(target_deg=np.rad2deg(servo_target), n_substeps=self.substeps)

        # 若处于可视化模式，同步刷新 3D 视窗
        if self.render_mode == "human":
            self.render()

        # 3. 计算物理与几何指标
        ee_pos = self.simulator.end_effector_position()
        delta_p = self.target_pos - ee_pos
        dist = float(np.linalg.norm(delta_p))
        if dist < self.min_dist:
            self.min_dist = dist

        qvel = self.data.qvel[:self.nu]
        qpos_norm = 2.0 * (curr_q - self.q_min) / (self.q_range + 1e-8) - 1.0

        is_success = False
        if dist < 0.015:
            is_success = bool(np.linalg.norm(qvel) < 0.5)
            self.success_streak = (
                self.success_streak + 1 if is_success else max(0, self.success_streak - 1)
            )
        else:
            self.success_streak = 0

        theta_err = 0.0
        if self.pose_mode:
            ee_quat = self.data.xquat[self.ee_body_id]
            dot_quat = np.abs(np.clip(np.dot(ee_quat, self.target_quat), -1.0, 1.0))
            theta_err = 2.0 * math.acos(dot_quat)

        terminated = bool(self.success_streak >= 8)
        truncated = bool(self.cur_step >= self.max_episode_steps)
        total_reward, reward_terms = compute_reward_terms(
            dist=dist, qvel=qvel, qpos_norm=qpos_norm, theta_err=theta_err,
            pose_mode=self.pose_mode, terminated=terminated, action=action,
            last_action=self.last_action, qvel_scale=self.qvel_max,
            delta_coef=self.delta_coef,
        )

        if self.reward_mode == "distance":
            total_reward = -dist / 0.10
            reward_terms = {"distance": total_reward}

        self.last_action[:] = action
        obs = self._get_obs()
        info = {
            "distance": dist,
            "dist_mm": dist * 1000.0,
            "min_dist_mm": self.min_dist * 1000.0,
            "is_success": is_success,
            "theta_err_deg": math.degrees(theta_err),
            "step": self.cur_step,
        }
        info["reward_terms"] = reward_terms
        return obs, total_reward, terminated, truncated, info

    def render(self):
        """渲染当前 3D 物理仿真视窗"""
        if self.viewer is None:
            self._init_viewer()
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

    def close(self):
        """释放资源与视窗"""
        if self.viewer is not None:
            try:
                self.viewer.close()
            except Exception:
                pass
