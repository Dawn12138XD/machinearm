"""双臂独立任意点位抓取强化学习环境（对称共享 8 维策略 + 课程学习）。

特性：
    - 同时控制左、右两臂各自抓取工作台两侧不同 (x, y, z) 支撑面上的方块；
    - 每次 step 返回左右两臂各自的 37 维观测字典，供同一个 8 维共享 PPO 策略并行推理；
    - 3 阶段课程学习（Stage 0 -> Stage 1 -> Stage 2）逐步扩大 (x, y, z, yaw) 随机范围；
    - 结合 pick-and-place 规范的分阶段奖励：接近 -> 张开对准 -> 双指接触夹持 -> 垂直抬起。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import mujoco as mj
import numpy as np


def _solve_box_qp(A: np.ndarray, b: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> np.ndarray:
    """纯 NumPy 求解 7-DoF 箱式约束二次规划 min_{lb<=x<=ub} 0.5*||A x - b||_2^2。"""
    H = A.T @ A + 1e-6 * np.eye(A.shape[1], dtype=np.float64)
    g = A.T @ b
    x = np.linalg.solve(H, g)
    if np.all((x >= lb) & (x <= ub)):
        return x
    # Nesterov 加速投影梯度法（Lipschitz 常数 L = ||H||_2）
    L = float(np.linalg.norm(H, ord=2))
    inv_L = 1.0 / max(L, 1e-8)
    x = np.clip(x, lb, ub)
    y = x.copy()
    t = 1.0
    for _ in range(18):
        grad = H @ y - g
        x_next = np.clip(y - inv_L * grad, lb, ub)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
    return x

from .scene_builder import (
    ARM_JOINT_NAMES,
    CUBE_HALF_SIZE,
    GRIPPER_JOINT_NAME,
    GRIPPER_OPEN_Q,
    HOME_Q,
    PEDESTAL_HALF_Z,
    SIDES,
    build_dual_arm_grasp_model,
)

OBS_DIM: int = 37
ACT_DIM: int = 8
MAX_DELTA_Q: float = 0.05  # 每步最大关节增量 [rad]
SUCCESS_LIFT_HEIGHT: float = 0.06  # 判定抓取成功的抬升高度 [m]
PREGRASP_Z_OFFSET: float = 0.032  # Reach 阶段预抓取目标在方块中心上方的高度偏移 [m]
PBRS_GAMMA: float = 0.99  # 势能差分奖励折扣因子（与 PPO gamma 一致）


@dataclass(frozen=True)
class CurriculumRange:
    """单个课程阶段的目标采样范围。"""

    x_range: Tuple[float, float]
    y_abs_range: Tuple[float, float]
    z_range: Tuple[float, float]
    yaw_range: Tuple[float, float]


CURRICULUM_STAGES: Dict[int, CurriculumRange] = {
    0: CurriculumRange(
        x_range=(0.305, 0.355),
        y_abs_range=(0.175, 0.225),
        z_range=(0.40, 0.44),
        yaw_range=(0.0, 0.0),
    ),
    1: CurriculumRange(
        x_range=(0.26, 0.39),
        y_abs_range=(0.15, 0.28),
        z_range=(0.36, 0.48),
        yaw_range=(-0.785, 0.785),
    ),
    2: CurriculumRange(
        x_range=(0.23, 0.40),
        y_abs_range=(0.14, 0.39),
        z_range=(0.34, 0.50),
        yaw_range=(-np.pi, np.pi),
    ),
}


class DualArmGraspEnv:
    """双臂独立抓取仿真环境。"""

    def __init__(
        self,
        *,
        stage: int = 0,
        phase: str = "full",
        frame_skip: int = 10,
        max_steps: int = 200,
        seed: int | None = None,
        residual_reach: bool = False,
        residual_scale: float = 0.25,
        ik_handoff_reset: bool = False,
        progress_reward: bool = False,
    ) -> None:
        if phase not in ("reach", "grasp", "full"):
            raise ValueError(f"不支持的 phase={phase!r}，应为 'reach' / 'grasp' / 'full'")
        self.model, self.data = build_dual_arm_grasp_model()
        self.stage = int(np.clip(stage, 0, 2))
        self.phase = phase
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.residual_reach = bool(residual_reach)
        self.residual_scale = float(residual_scale)
        self.ik_handoff_reset = bool(ik_handoff_reset)
        self.progress_reward = bool(progress_reward)
        self.rng = np.random.default_rng(seed)

        self.obs_dim = OBS_DIM
        self.action_dim = ACT_DIM

        # 缓存每臂关节/执行器/刚体/站点/碰撞体索引
        self._arm_qpos_idx: Dict[str, np.ndarray] = {}
        self._arm_dof_idx: Dict[str, np.ndarray] = {}
        self._arm_act_idx: Dict[str, np.ndarray] = {}
        self._arm_qmin: Dict[str, np.ndarray] = {}
        self._arm_qmax: Dict[str, np.ndarray] = {}

        self._grip_qpos_idx: Dict[str, int] = {}
        self._grip_act_idx: Dict[str, int] = {}
        self._grip_range: Dict[str, Tuple[float, float]] = {}

        self._tip_site_id: Dict[str, int] = {}
        self._j7_body_id: Dict[str, int] = {}
        self._mount_site_id: Dict[str, int] = {}
        self._obj_body_id: Dict[str, int] = {}
        self._obj_qpos_adr: Dict[str, int] = {}
        self._obj_dof_adr: Dict[str, int] = {}
        self._obj_geom_id: Dict[str, int] = {}
        self._pad_fixed_geom_id: Dict[str, int] = {}
        self._pad_moving_geom_id: Dict[str, int] = {}
        self._ped_mocap_id: Dict[str, int] = {}

        for side in SIDES:
            q_idx, v_idx, a_idx, qmin, qmax = [], [], [], [], []
            for jname in ARM_JOINT_NAMES:
                jid = self.model.joint(f"{side}_{jname}").id
                q_idx.append(self.model.jnt_qposadr[jid])
                v_idx.append(self.model.jnt_dofadr[jid])
                qmin.append(self.model.jnt_range[jid, 0])
                qmax.append(self.model.jnt_range[jid, 1])
                a_idx.append(self.model.actuator(f"{side}_{jname}_pos").id)
            self._arm_qpos_idx[side] = np.asarray(q_idx, dtype=np.int32)
            self._arm_dof_idx[side] = np.asarray(v_idx, dtype=np.int32)
            self._arm_act_idx[side] = np.asarray(a_idx, dtype=np.int32)
            self._arm_qmin[side] = np.asarray(qmin, dtype=np.float64)
            self._arm_qmax[side] = np.asarray(qmax, dtype=np.float64)

            gjid = self.model.joint(f"{side}_{GRIPPER_JOINT_NAME}").id
            self._grip_qpos_idx[side] = int(self.model.jnt_qposadr[gjid])
            self._grip_act_idx[side] = int(self.model.actuator(f"{side}_{GRIPPER_JOINT_NAME}_pos").id)
            self._grip_range[side] = (
                float(self.model.jnt_range[gjid, 0]),
                float(self.model.jnt_range[gjid, 1]),
            )

            self._tip_site_id[side] = int(self.model.site(f"{side}_gripper_tip").id)
            self._j7_body_id[side] = int(self.model.body(f"{side}_joint7").id)
            self._mount_site_id[side] = int(self.model.site(f"{side}_mount_reference").id)
            self._obj_body_id[side] = int(self.model.body(f"{side}_object").id)
            ojid = self.model.joint(f"{side}_object_free").id
            self._obj_qpos_adr[side] = int(self.model.jnt_qposadr[ojid])
            self._obj_dof_adr[side] = int(self.model.jnt_dofadr[ojid])
            self._obj_geom_id[side] = int(self.model.geom(f"{side}_object_geom").id)
            self._pad_fixed_geom_id[side] = int(self.model.geom(f"{side}_pad_fixed").id)
            self._pad_moving_geom_id[side] = int(self.model.geom(f"{side}_pad_moving").id)
            ped_bid = self.model.body(f"{side}_pedestal").id
            self._ped_mocap_id[side] = int(self.model.body_mocapid[ped_bid])

        # 运行态状态
        self.step_count: int = 0
        self._surface_z: Dict[str, float] = {"left": 0.42, "right": 0.42}
        self._prev_dist: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._prev_pad_dist: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._prev_pre_dist: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._prev_lift: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._prev_phi: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._prev_progress: Dict[str, float] = {"left": 0.0, "right": 0.0}
        self._pinched_once: Dict[str, bool] = {"left": False, "right": False}
        self._prev_action: Dict[str, np.ndarray] = {
            "left": np.zeros(ACT_DIM, dtype=np.float32),
            "right": np.zeros(ACT_DIM, dtype=np.float32),
        }
        self._success_flags: Dict[str, bool] = {"left": False, "right": False}
        self._dropped_flags: Dict[str, bool] = {"left": False, "right": False}
        self._ik_data = mj.MjData(self.model)
        mj.mj_forward(self.model, self._ik_data)
        self._ik_goal_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._ik_last_tip: Dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._ik_stall_steps: Dict[str, int] = {"left": 0, "right": 0}
        self._ik_escape_steps: Dict[str, int] = {"left": 0, "right": 0}

    def set_stage(self, stage: int) -> None:
        """切换课程学习阶段 (0, 1, 2)。"""
        self.stage = int(np.clip(stage, 0, 2))

    def reset(self, *, stage: int | None = None) -> Dict[str, np.ndarray]:
        """重置双臂姿态、支撑台高度与左右目标方块。"""
        if stage is not None:
            self.set_stage(stage)

        mj.mj_resetData(self.model, self.data)
        self.step_count = 0
        self._ik_goal_cache.clear()
        for side in SIDES:
            self._ik_last_tip[side] = None
            self._ik_stall_steps[side] = 0
            self._ik_escape_steps[side] = 0
        cfg = CURRICULUM_STAGES[self.stage]

        for side in SIDES:
            # 1. 重置机械臂到桌面准备姿态 + 轻微随机扰动
            jitter = self.rng.uniform(-0.04, 0.04, size=7)
            q_init = np.clip(HOME_Q[side] + jitter, self._arm_qmin[side], self._arm_qmax[side])
            self.data.qpos[self._arm_qpos_idx[side]] = q_init
            self.data.ctrl[self._arm_act_idx[side]] = q_init

            self.data.qpos[self._grip_qpos_idx[side]] = GRIPPER_OPEN_Q
            self.data.ctrl[self._grip_act_idx[side]] = GRIPPER_OPEN_Q

            # 2. 随机采样支撑台与目标位姿
            x = float(self.rng.uniform(*cfg.x_range))
            y_abs = float(self.rng.uniform(*cfg.y_abs_range))
            y = y_abs if side == "left" else -y_abs
            z_surf = float(self.rng.uniform(*cfg.z_range))
            yaw = float(self.rng.uniform(*cfg.yaw_range))
            self._surface_z[side] = z_surf

            mid = self._ped_mocap_id[side]
            self.data.mocap_pos[mid] = [x, y, z_surf - PEDESTAL_HALF_Z]
            self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

            # 物体置于支撑台表面上方 1mm
            qadr = self._obj_qpos_adr[side]
            self.data.qpos[qadr : qadr + 3] = [x, y, z_surf + CUBE_HALF_SIZE + 0.001]
            self.data.qpos[qadr + 3 : qadr + 7] = [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)]
            dadr = self._obj_dof_adr[side]
            self.data.qvel[dadr : dadr + 6] = 0.0

            self._prev_action[side].fill(0.0)
            self._prev_lift[side] = 0.0
            self._pinched_once[side] = False
            self._success_flags[side] = False
            self._dropped_flags[side] = False

        # 物理稳定几步让方块落稳在支撑台上
        for _ in range(15):
            mj.mj_step(self.model, self.data)

        if self.phase == "grasp":
            if self.ik_handoff_reset:
                # 方法 B：使用真实 1A 物理有界 IK 闭环走到预抓取交接条件，对齐端到端真实初态分布
                reach_phases = {"left": "reach", "right": "reach"}
                for _ in range(120):
                    ik_acts = self.compute_ik_reach_actions()
                    self.step(ik_acts, side_phases=reach_phases)
                    all_ready = True
                    for side in SIDES:
                        tip = self.data.site_xpos[self._tip_site_id[side]]
                        obj = self.data.xpos[self._obj_body_id[side]]
                        pre_dist = float(np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip))
                        align = max(0.0, float(-self.data.xmat[self._j7_body_id[side]].reshape(3, 3)[2, 0]))
                        if not (pre_dist < 0.024 and align > 0.90):
                            all_ready = False
                            break
                    if all_ready:
                        break
                self.step_count = 0
                for side in SIDES:
                    self._prev_lift[side] = 0.0
                    self._pinched_once[side] = False
                    self._success_flags[side] = False
                    self._dropped_flags[side] = False
            else:
                for side in SIDES:
                    obj = self.data.xpos[self._obj_body_id[side]].copy()
                    jitter_xyz = np.array(
                        [
                            float(self.rng.uniform(-0.018, 0.018)),
                            float(self.rng.uniform(-0.018, 0.018)),
                            float(self.rng.uniform(-0.010, 0.014)),
                        ],
                        dtype=np.float64,
                    )
                    self._move_to_pregrasp(side, obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET]) + jitter_xyz)
                    # 注入轻微随机关节初速，使 Grasp 策略鲁棒适应 Reach 交接瞬间的非零速度
                    self.data.qvel[self._arm_dof_idx[side]] = self.rng.uniform(-0.15, 0.15, size=7)
                mj.mj_forward(self.model, self.data)

        contacts = self._inspect_pad_contacts()
        for side in SIDES:
            tip = self.data.site_xpos[self._tip_site_id[side]]
            obj = self.data.xpos[self._obj_body_id[side]]
            dist = float(np.linalg.norm(obj - tip))
            self._prev_dist[side] = dist
            self._prev_pre_dist[side] = float(
                np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip)
            )
            pf = self.data.geom_xpos[self._pad_fixed_geom_id[side]]
            pm = self.data.geom_xpos[self._pad_moving_geom_id[side]]
            self._prev_pad_dist[side] = float(np.linalg.norm(obj - 0.5 * (pf + pm)))
            j7_xmat = self.data.xmat[self._j7_body_id[side]].reshape(3, 3)
            align = max(0.0, float(-j7_xmat[2, 0]))
            gmin, gmax = self._grip_range[side]
            grip_q = float(self.data.qpos[self._grip_qpos_idx[side]])
            grip_close_ratio = float(np.clip((grip_q - gmin) / max(gmax - gmin, 1e-6), 0.0, 1.0))
            fixed_hit, moving_hit = contacts[side]
            lift_h = max(0.0, float(obj[2]) - (self._surface_z[side] + CUBE_HALF_SIZE))
            self._prev_phi[side] = self._compute_potential(
                dist=dist,
                align=align,
                grip_close_ratio=grip_close_ratio,
                fixed_hit=fixed_hit,
                moving_hit=moving_hit,
                is_valid_pinch=False,
                lift_h=lift_h,
            )
            pad_dz = float(0.5 * (pf[2] + pm[2]) - obj[2])
            self._prev_progress[side] = self._compute_progress_score(
                pad_dist=self._prev_pad_dist[side],
                pad_dz=pad_dz,
                align=align,
                grip_close_ratio=grip_close_ratio,
                fixed_hit=fixed_hit,
                moving_hit=moving_hit,
                is_valid_pinch=False,
                lift_h=lift_h,
            )

        return {side: self._get_side_obs(side) for side in SIDES}

    def step(
        self,
        actions: Dict[str, np.ndarray],
        side_phases: Optional[Dict[str, str]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], bool, Dict[str, object]]:
        """执行一步双臂控制，返回每臂观测、每臂奖励、回合结束标志及诊断信息。"""
        self.step_count += 1
        clipped_actions: Dict[str, np.ndarray] = {}

        for side in SIDES:
            act = np.asarray(actions[side], dtype=np.float32)
            act = np.clip(act, -1.0, 1.0)
            ctrl_phase = side_phases.get(side, self.phase) if side_phases is not None else self.phase
            if self.residual_reach and ctrl_phase == "reach":
                base_act = self.compute_ik_reach_action(side)
                eff_act = base_act.copy()
                eff_act[:7] = np.clip(base_act[:7] + self.residual_scale * act[:7], -1.0, 1.0)
                act = eff_act
            clipped_actions[side] = act

            q_curr = self.data.qpos[self._arm_qpos_idx[side]]
            q_cmd = np.clip(
                q_curr + MAX_DELTA_Q * act[:7],
                self._arm_qmin[side],
                self._arm_qmax[side],
            )
            self.data.ctrl[self._arm_act_idx[side]] = q_cmd

            gmin, gmax = self._grip_range[side]
            if ctrl_phase == "reach":
                grip_cmd = GRIPPER_OPEN_Q
            elif ctrl_phase == "grasp":
                pf = self.data.geom_xpos[self._pad_fixed_geom_id[side]]
                pm = self.data.geom_xpos[self._pad_moving_geom_id[side]]
                pad_mid = 0.5 * (pf + pm)
                obj_pos = self.data.xpos[self._obj_body_id[side]]
                pre_pd = float(np.linalg.norm(obj_pos - pad_mid))
                pre_dz = float(pad_mid[2] - obj_pos[2])
                f_hit, m_hit = self._inspect_pad_contacts()[side]
                if (pre_pd < 0.026 and abs(pre_dz) < 0.024) or (f_hit and m_hit):
                    grip_cmd = gmin + 0.5 * (float(act[7]) + 1.0) * (gmax - gmin)
                else:
                    grip_cmd = gmin
            else:
                grip_cmd = gmin + 0.5 * (float(act[7]) + 1.0) * (gmax - gmin)
            self.data.ctrl[self._grip_act_idx[side]] = grip_cmd

        for _ in range(self.frame_skip):
            mj.mj_step(self.model, self.data)

        contacts = self._inspect_pad_contacts()
        tip_left = self.data.site_xpos[self._tip_site_id["left"]]
        tip_right = self.data.site_xpos[self._tip_site_id["right"]]
        inter_arm_dist = float(np.linalg.norm(tip_left - tip_right))
        arm_collision_penalty = -0.5 if inter_arm_dist < 0.08 else 0.0

        rewards: Dict[str, float] = {}
        info: Dict[str, object] = {
            "stage": self.stage,
            "inter_arm_dist": inter_arm_dist,
        }

        for side in SIDES:
            tip = self.data.site_xpos[self._tip_site_id[side]]
            obj = self.data.xpos[self._obj_body_id[side]]
            dist = float(np.linalg.norm(obj - tip))
            pre_dist = float(np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip))
            pf = self.data.geom_xpos[self._pad_fixed_geom_id[side]]
            pm = self.data.geom_xpos[self._pad_moving_geom_id[side]]
            pad_mid = 0.5 * (pf + pm)
            pad_dist = float(np.linalg.norm(obj - pad_mid))
            pad_dz = float(pad_mid[2] - obj[2])

            z_rest = self._surface_z[side] + CUBE_HALF_SIZE
            lift_h = max(0.0, float(obj[2]) - z_rest)

            fixed_hit, moving_hit = contacts[side]
            pinched = fixed_hit and moving_hit

            j7_xmat = self.data.xmat[self._j7_body_id[side]].reshape(3, 3)
            align = max(0.0, float(-j7_xmat[2, 0]))

            gmin, gmax = self._grip_range[side]
            grip_q = float(self.data.qpos[self._grip_qpos_idx[side]])
            grip_close_ratio = float(np.clip((grip_q - gmin) / max(gmax - gmin, 1e-6), 0.0, 1.0))
            is_valid_pinch = pinched and (grip_close_ratio > 0.16 or float(clipped_actions[side][7]) > 0.0)

            act_diff = clipped_actions[side] - self._prev_action[side]
            r_smooth = -0.01 * float(np.dot(act_diff, act_diff))
            self._prev_action[side] = clipped_actions[side]

            if self.phase == "reach":
                # 粗引导 + 近距陡峭精准引导，打破 2~3cm 悬停躺平区
                r_pre = 1.5 / (1.0 + 20.0 * pre_dist) + 2.5 / (1.0 + 100.0 * pre_dist)
                r_prog = 15.0 * (self._prev_pre_dist[side] - pre_dist)
                self._prev_pre_dist[side] = pre_dist
                self._prev_dist[side] = dist
                r_align = 0.6 * align
                r_touch_pen = -0.5 if (fixed_hit or moving_hit) else 0.0
                # 与 eval.py / Studio 两阶段滞回交接标准对齐 (pre_dist < 0.024 and align > 0.90)
                side_success = pre_dist < 0.024 and align > 0.90 and not fixed_hit and not moving_hit
                r_success = 0.0
                if side_success:
                    r_success = 4.0 if self._success_flags[side] else 20.0
                    self._success_flags[side] = True
                rewards[side] = float(r_pre + r_prog + r_align + r_touch_pen + r_success + r_smooth + arm_collision_penalty)
                info[f"{side}_dist"] = dist
                info[f"{side}_pre_dist"] = pre_dist
                info[f"{side}_lift"] = lift_h
                info[f"{side}_pinched"] = pinched
                info[f"{side}_success"] = self._success_flags[side]
                continue

            if self.phase == "grasp":
                in_pocket = (pad_dist < 0.026 and abs(pad_dz) < 0.024) or pinched
                if self.progress_reward:
                    self._prev_pad_dist[side] = pad_dist
                    self._prev_dist[side] = dist
                    self._prev_lift[side] = lift_h
                    score = self._compute_progress_score(
                        pad_dist=pad_dist,
                        pad_dz=pad_dz,
                        align=align,
                        grip_close_ratio=grip_close_ratio,
                        fixed_hit=fixed_hit,
                        moving_hit=moving_hit,
                        is_valid_pinch=is_valid_pinch,
                        lift_h=lift_h,
                    )
                    # 严格 PBRS 差分：悬停不动时 gamma*S - S < 0，彻底消除原地蹭分
                    r_pbrs = 35.0 * (PBRS_GAMMA * score - self._prev_progress[side])
                    self._prev_progress[side] = score

                    r_milestone = 0.0
                    if in_pocket and is_valid_pinch and not self._pinched_once[side]:
                        r_milestone += 3.0
                        self._pinched_once[side] = True

                    side_success = lift_h >= SUCCESS_LIFT_HEIGHT and pad_dist < 0.045 and (fixed_hit or moving_hit)
                    r_success = 0.0
                    if side_success:
                        r_success = 1.5 if self._success_flags[side] else 12.0
                        self._success_flags[side] = True

                    r_drop = 0.0
                    if float(obj[2]) < self._surface_z[side] - 0.03:
                        if not self._dropped_flags[side]:
                            r_drop = -3.0
                            self._dropped_flags[side] = True

                    r_time = 0.0 if side_success else -0.04
                    rewards[side] = float(r_pbrs + r_milestone + r_success + r_drop + r_time + r_smooth + arm_collision_penalty)
                    info[f"{side}_dist"] = dist
                    info[f"{side}_pad_dist"] = pad_dist
                    info[f"{side}_lift"] = lift_h
                    info[f"{side}_pinched"] = pinched
                    info[f"{side}_success"] = self._success_flags[side]
                    continue

                r_center = 2.0 / (1.0 + 35.0 * pad_dist)
                r_prog = 15.0 * (self._prev_pad_dist[side] - pad_dist)
                self._prev_pad_dist[side] = pad_dist
                self._prev_dist[side] = dist
                r_align = 0.25 * align

                # 只有指垫真正套到方块两侧 (|dz| < 2.4cm 且 pad_dist < 2.6cm) 或双指接触时才给闭爪奖励
                if in_pocket:
                    r_grip = 1.5 * min(grip_close_ratio / 0.30, 1.0)
                else:
                    r_grip = 0.0

                r_milestone = 0.0
                if in_pocket and is_valid_pinch and not self._pinched_once[side]:
                    r_milestone += 12.0
                    self._pinched_once[side] = True

                r_lift = 0.0
                if (in_pocket and is_valid_pinch) or (pad_dist < 0.022 and (fixed_hit or moving_hit) and grip_close_ratio > 0.15):
                    lift_delta = lift_h - self._prev_lift[side]
                    r_lift = 180.0 * lift_delta + 12.0 * min(lift_h / SUCCESS_LIFT_HEIGHT, 1.2)
                self._prev_lift[side] = lift_h

                side_success = lift_h >= SUCCESS_LIFT_HEIGHT and pad_dist < 0.045 and (fixed_hit or moving_hit)
                r_success = 0.0
                if side_success:
                    r_success = 5.0 if self._success_flags[side] else 25.0
                    self._success_flags[side] = True

                r_drop = 0.0
                if float(obj[2]) < self._surface_z[side] - 0.03:
                    if not self._dropped_flags[side]:
                        r_drop = -3.0
                        self._dropped_flags[side] = True

                rewards[side] = float(
                    r_center + r_prog + r_align + r_grip + r_milestone + r_lift + r_success + r_drop + r_smooth + arm_collision_penalty
                )
                info[f"{side}_dist"] = dist
                info[f"{side}_pad_dist"] = pad_dist
                info[f"{side}_lift"] = lift_h
                info[f"{side}_pinched"] = pinched
                info[f"{side}_success"] = self._success_flags[side]
                continue

            # phase == "full": 完整端到端评估奖励
            # 1. 清晰近距离接近与朝向对齐引导（5cm->1cm 梯度陡峭，同时仍远低于抬升收益）
            r_reach = 1.5 / (1.0 + 25.0 * dist)
            r_progress = 12.0 * (self._prev_dist[side] - dist)
            self._prev_dist[side] = dist
            r_align = 0.25 * align

            # 2. 预抓取张开引导 + 包络内闭合引导（套入方块 2.1cm 内或双指接触再闭合）
            if (fixed_hit and moving_hit) or dist < 0.021:
                r_grip = 0.8 * min(grip_close_ratio / 0.30, 1.0)
            else:
                r_grip = -0.3 * grip_close_ratio

            # 3. 一次性双指夹持里程碑
            r_milestone = 0.0
            if dist < 0.048 and is_valid_pinch and not self._pinched_once[side]:
                r_milestone += 8.0
                self._pinched_once[side] = True

            # 4. 强力抬升引导与成功奖励（抬起 6cm 后每步收益约 6~10 分，远超台面贴靠）
            r_lift = 0.0
            if is_valid_pinch or (dist < 0.045 and (fixed_hit or moving_hit) and grip_close_ratio > 0.15):
                lift_delta = lift_h - self._prev_lift[side]
                r_lift = 150.0 * lift_delta + 8.0 * min(lift_h / SUCCESS_LIFT_HEIGHT, 1.2)
            self._prev_lift[side] = lift_h

            side_success = lift_h >= SUCCESS_LIFT_HEIGHT and dist < 0.055 and (fixed_hit or moving_hit)
            r_success = 0.0
            if side_success:
                r_success = 4.0 if self._success_flags[side] else 20.0
                self._success_flags[side] = True

            # 5. 掉落与动作平滑惩罚
            r_drop = 0.0
            if float(obj[2]) < self._surface_z[side] - 0.03:
                if not self._dropped_flags[side]:
                    r_drop = -3.0
                    self._dropped_flags[side] = True

            self._prev_action[side] = clipped_actions[side]

            rewards[side] = float(
                r_reach
                + r_progress
                + r_align
                + r_grip
                + r_milestone
                + r_lift
                + r_success
                + r_drop
                + r_smooth
                + arm_collision_penalty
            )

            info[f"{side}_dist"] = dist
            info[f"{side}_lift"] = lift_h
            info[f"{side}_pinched"] = pinched
            info[f"{side}_success"] = self._success_flags[side]

        done = (
            self.step_count >= self.max_steps
            or (self._success_flags["left"] and self._success_flags["right"])
            or (self._dropped_flags["left"] and self._dropped_flags["right"])
        )
        obs = {side: self._get_side_obs(side) for side in SIDES}
        return obs, rewards, done, info

    def _get_target_axes(self, side: str) -> Tuple[np.ndarray, np.ndarray]:
        """计算期望抓手竖直下探方向 des_x 及与方块最近 90° 边面匹配的开合方向 des_y。"""
        des_x = np.array([0.12, 0.0, -0.9927], dtype=np.float64)
        des_x /= np.linalg.norm(des_x)

        qadr = self._obj_qpos_adr[side]
        quat = self.data.qpos[qadr + 3 : qadr + 7]
        yaw = float(2.0 * np.arctan2(quat[3], quat[0]))
        j7_y = self.data.xmat[self._j7_body_id[side]].reshape(3, 3)[:, 1]

        best_y = None
        best_dot = -2.0
        for k in range(4):
            ang = yaw + 0.5 * np.pi * k
            cand = np.array([np.cos(ang), np.sin(ang), 0.0], dtype=np.float64)
            cand = cand - float(np.dot(cand, des_x)) * des_x
            cand /= max(float(np.linalg.norm(cand)), 1e-8)
            d = float(np.dot(cand, j7_y))
            if d > best_dot:
                best_dot = d
                best_y = cand
        assert best_y is not None
        return des_x, best_y

    def _solve_global_ik(
        self,
        side: str,
        target_pos: np.ndarray,
        des_x: np.ndarray,
        des_y: np.ndarray,
        q_current: np.ndarray,
    ) -> np.ndarray:
        """多初值有界阻尼牛顿法求解全局最优目标关节角 q*（避开限位死锁）。"""
        qidx = self._arm_qpos_idx[side]
        didx = self._arm_dof_idx[side]
        qmin = self._arm_qmin[side] + 0.03
        qmax = self._arm_qmax[side] - 0.03
        q_home = np.clip(HOME_Q[side], qmin, qmax)
        tip_id = self._tip_site_id[side]
        j7_id = self._j7_body_id[side]
        d = self._ik_data
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        seeds = [
            np.clip(q_current, qmin, qmax),
            q_home,
            np.clip(q_home + np.array([0.4, -0.3, 0.4, 0.2, -0.4, 0.3, -0.5]), qmin, qmax),
            np.clip(q_home + np.array([-0.4, 0.3, -0.4, -0.2, 0.4, -0.3, 0.5]), qmin, qmax),
        ]

        best_q = q_home.copy()
        best_score = float("inf")
        for seed_q in seeds:
            q = seed_q.copy()
            for _ in range(28):
                d.qpos[qidx] = q
                mj.mj_kinematics(self.model, d)
                mj.mj_comPos(self.model, d)
                tip = d.site_xpos[tip_id]
                xmat = d.xmat[j7_id].reshape(3, 3)
                pos_err = target_pos - tip
                rot_err = np.cross(xmat[:, 0], des_x) + 0.15 * np.cross(xmat[:, 1], des_y)
                if np.linalg.norm(pos_err) < 0.004 and float(np.dot(xmat[:, 0], des_x)) > 0.96:
                    break
                mj.mj_jacSite(self.model, d, jacp, jacr, tip_id)
                J = np.vstack([jacp[:, didx], jacr[:, didx]])
                err = np.concatenate([pos_err * 1.5, rot_err * 0.65])
                J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-3 * np.eye(6))
                dq = J_pinv @ err + (np.eye(7) - J_pinv @ J) @ (0.04 * (q_home - q))
                q = np.clip(q + np.clip(dq, -0.30, 0.30), qmin, qmax)

            d.qpos[qidx] = q
            mj.mj_kinematics(self.model, d)
            tip = d.site_xpos[tip_id]
            xmat = d.xmat[j7_id].reshape(3, 3)
            pos_cost = float(np.linalg.norm(target_pos - tip))
            rot_cost = (1.0 - float(np.dot(xmat[:, 0], des_x))) + 0.10 * (1.0 - float(np.dot(xmat[:, 1], des_y)))
            margin = float(np.min(np.minimum(q - self._arm_qmin[side], self._arm_qmax[side] - q)))
            dist_q = float(np.linalg.norm(q - q_current))
            max_qdiff = float(np.max(np.abs(q - q_current)))
            flip_pen = max(0.0, max_qdiff - 1.5) * 4.0
            score = pos_cost * 25.0 + rot_cost * 1.5 - min(margin, 0.25) * 0.25 + dist_q * 0.35 + flip_pen
            if score < best_score:
                best_score = score
                best_q = q.copy()
                if pos_cost < 0.006 and float(np.dot(xmat[:, 0], des_x)) > 0.95 and margin > 0.06 and max_qdiff < 1.5:
                    break
        return best_q

    def compute_ik_reach_action(self, side: str) -> np.ndarray:
        """计算混合全局多初值 IK + 局部有界 QP-IK 动作（返回 [-1, 1] 标准 8 维动作）。

        Brief:
            结合 TRAC-IK 全局多初值求解与 mink 风格有界 QP 微分控制：
            1. 远距离/高空航点阶段直接沿关节空间最短路径全速（MAX_DELTA_Q）直奔全局最优 q*；
            2. 接近目标（<= 3.8cm）后切换 scipy.optimize.lsq_linear 有界 QP-IK，在硬关节限位下做闭环精修并匹配方块偏航角。
        """
        qidx = self._arm_qpos_idx[side]
        didx = self._arm_dof_idx[side]
        q = self.data.qpos[qidx].copy()
        tip = self.data.site_xpos[self._tip_site_id[side]]
        obj = self.data.xpos[self._obj_body_id[side]]

        xy_dist = float(np.hypot(obj[0] - tip[0], obj[1] - tip[1]))
        # 连续平滑高度包络：远距离保持高空避障，靠近过程平滑下沉，消除阶跃切换引起的急停急加速顿挫
        z_hover = 0.055 * float(np.clip((xy_dist - 0.025) / 0.075, 0.0, 1.0))
        target_pos = obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET + z_hover], dtype=np.float64)

        des_x, des_y = self._get_target_axes(side)
        dist_to_target = float(np.linalg.norm(target_pos - tip))
        prev_tip = self._ik_last_tip[side]
        if prev_tip is None or float(np.linalg.norm(tip - prev_tip)) >= 0.0012:
            self._ik_stall_steps[side] = 0
        else:
            self._ik_stall_steps[side] += 1
        self._ik_last_tip[side] = tip.copy()

        if self._ik_escape_steps[side] > 0:
            self._ik_escape_steps[side] -= 1
            if self._ik_escape_steps[side] == 0:
                self._ik_goal_cache.pop(side, None)
                self._ik_stall_steps[side] = 0
        elif dist_to_target > 0.060 and self._ik_stall_steps[side] >= 15:
            # 仅当末端连续 15 步几乎完全不动（<1.2mm/步）时判定物理卡死，触发固定安全高度脱困
            self._ik_escape_steps[side] = 8
            self._ik_stall_steps[side] = 0

        if self._ik_escape_steps[side] == 0 and dist_to_target > 0.10:
            # 仅超大跨度 (> 10cm) 时先沿全局最优 q* 直达；进入 10cm 内全程由平滑连续 Box-QP 接管消除顿挫
            goal_sig = np.concatenate([target_pos, des_x, des_y])
            cached = self._ik_goal_cache.get(side)
            if cached is None or float(np.linalg.norm(goal_sig[:3] - cached[0][:3])) > 0.020 or float(np.linalg.norm(goal_sig[6:] - cached[0][6:])) > 0.25:
                q_star = self._solve_global_ik(side, target_pos, des_x, des_y, q)
                self._ik_goal_cache[side] = (goal_sig.copy(), q_star)
            else:
                q_star = cached[1]
            q_diff = q_star - q
        else:
            q_diff = np.zeros(7, dtype=np.float64)

        if self._ik_escape_steps[side] == 0 and dist_to_target > 0.10 and float(np.max(np.abs(q_diff))) > 0.05:
            # 阶段 A：关节空间全速直达 q*
            dq = q_diff
        else:
            # 阶段 B：带硬关节限位与排斥梯度的有界 QP-IK 闭环精修 / 脱困
            j7_xmat = self.data.xmat[self._j7_body_id[side]].reshape(3, 3)
            if self._ik_escape_steps[side] > 0:
                escape_target = np.array([tip[0] + 0.35 * (obj[0] - tip[0]), tip[1] + 0.35 * (obj[1] - tip[1]), obj[2] + 0.11], dtype=np.float64)
                pos_err = escape_target - tip
            else:
                pos_err = target_pos - tip
            rot_err = np.cross(j7_xmat[:, 0], des_x) + 0.12 * np.cross(j7_xmat[:, 1], des_y)

            jacp = np.zeros((3, self.model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.model.nv), dtype=np.float64)
            mj.mj_jacSite(self.model, self.data, jacp, jacr, self._tip_site_id[side])

            # 关节限位排斥势垒梯度，提前将贴近限位的关节拉回安全区
            d_hi = np.maximum(self._arm_qmax[side] - q, 0.02)
            d_lo = np.maximum(q - self._arm_qmin[side], 0.02)
            limit_grad = np.clip(1.0 / d_hi - 1.0 / d_lo, -1.5, 1.5)
            reg_dq = 0.05 * (HOME_Q[side] - q) - 0.03 * limit_grad

            A = np.vstack([
                jacp[:, didx] * 12.0,
                jacr[:, didx] * 1.2,
                np.eye(7) * 0.04,
            ])
            b = np.concatenate([
                pos_err * 12.0,
                rot_err * 1.2,
                0.04 * reg_dq,
            ])
            lb = np.maximum(self._arm_qmin[side] - q, -MAX_DELTA_Q)
            ub = np.minimum(self._arm_qmax[side] - q, MAX_DELTA_Q)
            ub = np.maximum(ub, lb + 1e-6)
            dq = _solve_box_qp(A, b, lb, ub)

        max_abs = float(np.max(np.abs(dq)))
        if max_abs > MAX_DELTA_Q:
            dq = dq * (MAX_DELTA_Q / max_abs)

        act = np.zeros(ACT_DIM, dtype=np.float32)
        act[:7] = np.clip(dq / MAX_DELTA_Q, -1.0, 1.0)
        act[7] = -1.0
        return act

    def compute_ik_reach_actions(self) -> Dict[str, np.ndarray]:
        """返回左右臂当前的物理有界 IK Reach 动作字典。"""
        return {side: self.compute_ik_reach_action(side) for side in SIDES}

    def compute_ik_retract_action(self, side: str, safe_z: float) -> np.ndarray:
        """生成张爪垂直抬升避障的 Box-QP IK 动作，用于顶死解套或掉落恢复。"""
        qidx = self._arm_qpos_idx[side]
        didx = self._arm_dof_idx[side]
        q = self.data.qpos[qidx].copy()
        tip = self.data.site_xpos[self._tip_site_id[side]].copy()
        j7_xmat = self.data.xmat[self._j7_body_id[side]].reshape(3, 3)

        target_pos = np.array([tip[0], tip[1], float(safe_z)], dtype=np.float64)
        pos_err = target_pos - tip
        des_x = np.array([0.15, 0.0, -0.988], dtype=np.float64)
        des_x /= np.linalg.norm(des_x)
        rot_err = np.cross(j7_xmat[:, 0], des_x)

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mj.mj_jacSite(self.model, self.data, jacp, jacr, self._tip_site_id[side])

        d_hi = np.maximum(self._arm_qmax[side] - q, 0.02)
        d_lo = np.maximum(q - self._arm_qmin[side], 0.02)
        limit_grad = np.clip(1.0 / d_hi - 1.0 / d_lo, -1.5, 1.5)
        reg_dq = 0.08 * (HOME_Q[side] - q) - 0.03 * limit_grad

        A = np.vstack([
            jacp[:, didx] * 12.0,
            jacr[:, didx] * 1.2,
            np.eye(7) * 0.05,
        ])
        b = np.concatenate([
            pos_err * 12.0,
            rot_err * 1.2,
            0.05 * reg_dq,
        ])
        lb = np.maximum(self._arm_qmin[side] - q, -MAX_DELTA_Q)
        ub = np.minimum(self._arm_qmax[side] - q, MAX_DELTA_Q)
        ub = np.maximum(ub, lb + 1e-6)
        dq = _solve_box_qp(A, b, lb, ub)
        max_abs = float(np.max(np.abs(dq)))
        if max_abs > MAX_DELTA_Q:
            dq = dq * (MAX_DELTA_Q / max_abs)

        act = np.zeros(ACT_DIM, dtype=np.float32)
        act[:7] = np.clip(dq / MAX_DELTA_Q, -1.0, 1.0)
        act[7] = -1.0
        return act

    def _move_to_pregrasp(self, side: str, target_pos: np.ndarray, n_iters: int = 25) -> None:
        """使用阻尼最小二乘 IK 将指定臂快速移至方块上方预抓取位姿，供 grasp 阶段起步。"""
        qidx = self._arm_qpos_idx[side]
        didx = self._arm_dof_idx[side]
        qmin, qmax = self._arm_qmin[side], self._arm_qmax[side]
        q = self.data.qpos[qidx].copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        des_x = np.array([0.15, 0.0, -0.988], dtype=np.float64)
        des_x /= np.linalg.norm(des_x)

        for _ in range(n_iters):
            self.data.qpos[qidx] = q
            mj.mj_forward(self.model, self.data)
            tip = self.data.site_xpos[self._tip_site_id[side]]
            j7_xmat = self.data.xmat[self._j7_body_id[side]].reshape(3, 3)
            pos_err = target_pos - tip
            rot_err = np.cross(j7_xmat[:, 0], des_x)
            err = np.concatenate([pos_err * 2.5, rot_err * 0.6])
            mj.mj_jacSite(self.model, self.data, jacp, jacr, self._tip_site_id[side])
            J = np.vstack([jacp[:, didx], jacr[:, didx]])
            J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-2 * np.eye(6))
            dq = J_pinv @ err
            q = np.clip(q + 0.5 * dq, qmin + 0.05, qmax - 0.05)

        self.data.qpos[qidx] = q
        self.data.ctrl[self._arm_act_idx[side]] = q
        self.data.qvel[didx] = 0.0
        self.data.qpos[self._grip_qpos_idx[side]] = GRIPPER_OPEN_Q
        self.data.ctrl[self._grip_act_idx[side]] = GRIPPER_OPEN_Q

    @staticmethod
    def _compute_potential(
        *,
        dist: float,
        align: float,
        grip_close_ratio: float,
        fixed_hit: bool,
        moving_hit: bool,
        is_valid_pinch: bool,
        lift_h: float,
    ) -> float:
        """计算单臂有界状态势能 Phi(s)，供 PBRS 差分塑形奖励使用。"""
        phi_reach = 3.0 / (1.0 + 12.0 * dist)
        phi_align = 0.8 * align
        if (fixed_hit and moving_hit) or dist < 0.030:
            phi_close = 2.0 * min(grip_close_ratio / 0.30, 1.0)
        else:
            phi_close = -0.6 * grip_close_ratio

        phi_lift = 0.0
        if is_valid_pinch or (dist < 0.048 and (fixed_hit or moving_hit) and grip_close_ratio > 0.15):
            phi_lift = 1.0 + 7.0 * min(lift_h / SUCCESS_LIFT_HEIGHT, 1.3)

        return float(phi_reach + phi_align + phi_close + phi_lift)

    @staticmethod
    def _compute_progress_score(
        *,
        pad_dist: float,
        pad_dz: float,
        align: float,
        grip_close_ratio: float,
        fixed_hit: bool,
        moving_hit: bool,
        is_valid_pinch: bool,
        lift_h: float,
    ) -> float:
        """计算单调过程进展打分 S(s) ∈ [0, 1]，配合严格 PBRS 消除原地悬停蹭分。"""
        s_pocket = 0.25 * float(np.exp(-30.0 * pad_dist)) + 0.10 * align
        in_pocket = (pad_dist < 0.026 and abs(pad_dz) < 0.024) or (fixed_hit and moving_hit)
        s_grip = 0.0
        if in_pocket:
            s_grip = 0.10 * min(grip_close_ratio / 0.30, 1.0) + (0.15 if is_valid_pinch else 0.0)
        s_lift = 0.0
        if (in_pocket and is_valid_pinch) or (pad_dist < 0.024 and (fixed_hit or moving_hit) and grip_close_ratio > 0.15):
            s_lift = 0.40 * min(lift_h / SUCCESS_LIFT_HEIGHT, 1.0)
        return float(np.clip(s_pocket + s_grip + s_lift, 0.0, 1.0))

    def _inspect_pad_contacts(self) -> Dict[str, Tuple[bool, bool]]:
        """检查左右夹爪固定指垫与活动指垫是否接触各自待抓方块。"""
        hits = {
            "left": [False, False],
            "right": [False, False],
        }
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            for side in SIDES:
                og = self._obj_geom_id[side]
                if g1 != og and g2 != og:
                    continue
                other = g2 if g1 == og else g1
                if other == self._pad_fixed_geom_id[side]:
                    hits[side][0] = True
                elif other == self._pad_moving_geom_id[side]:
                    hits[side][1] = True
        return {side: (hits[side][0], hits[side][1]) for side in SIDES}

    def _get_side_obs(self, side: str) -> np.ndarray:
        """构造单臂 37 维归一化观测（镜像 y 轴坐标 + side_id 标识）。"""
        y_sign = 1.0 if side == "left" else -1.0
        side_id = 1.0 if side == "left" else -1.0

        q = self.data.qpos[self._arm_qpos_idx[side]]
        qmin, qmax = self._arm_qmin[side], self._arm_qmax[side]
        q_norm = 2.0 * (q - qmin) / (qmax - qmin) - 1.0

        dq = self.data.qvel[self._arm_dof_idx[side]]
        dq_norm = np.clip(dq / 3.0, -1.0, 1.0)

        gmin, gmax = self._grip_range[side]
        gq = float(self.data.qpos[self._grip_qpos_idx[side]])
        grip_norm = 2.0 * (gq - gmin) / (gmax - gmin) - 1.0

        mount_pos = self.data.site_xpos[self._mount_site_id[side]]
        tip_pos = self.data.site_xpos[self._tip_site_id[side]]
        obj_pos = self.data.xpos[self._obj_body_id[side]]

        tcp_local = (tip_pos - mount_pos).copy()
        tcp_local[1] *= y_sign

        obj_local = (obj_pos - mount_pos).copy()
        obj_local[1] *= y_sign

        rel_pos = (obj_pos - tip_pos).copy()
        rel_pos[1] *= y_sign

        dist = float(np.linalg.norm(obj_pos - tip_pos))
        z_above = float(obj_pos[2] - (self._surface_z[side] + CUBE_HALF_SIZE))

        contacts = self._inspect_pad_contacts()[side]
        c_flags = np.array([1.0 if contacts[0] else 0.0, 1.0 if contacts[1] else 0.0], dtype=np.float32)

        obs = np.concatenate(
            [
                np.array([side_id], dtype=np.float32),
                q_norm.astype(np.float32),
                dq_norm.astype(np.float32),
                np.array([grip_norm], dtype=np.float32),
                tcp_local.astype(np.float32),
                obj_local.astype(np.float32),
                rel_pos.astype(np.float32),
                np.array([dist, z_above], dtype=np.float32),
                c_flags,
                self._prev_action[side],
            ]
        )
        return obs
