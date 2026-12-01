#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机械臂轨迹控制与约束规划模块 (Trajectory & Kinematics Control Module)
==================================================================
运行环境：Anaconda t88 (MuJoCo 3.4.0)
核心功能：
  1. 关节物理限位与速度全约束机制 (Joint Limits & Velocity Constraints)
  2. 粒子群全局寻优逆运动学算法 (Constrained PSO-IK Solver)
  3. 五次多项式平滑轨迹规划算法 (Quintic Polynomial Trajectory with C^2 Continuity)
  4. 一体化轨迹生成与约束校验管道 (Integrated Trajectory Generation Pipeline)

dual_arm_control.py -> 限位内粒子 + MuJoCo 正运动学 -> 关节候选
                    -> spatial.py -> runtime.py / trajectory.py
本文件的粒子迭代来自 ttt/trajectory_controller.py。
TrajectoryPlanResult 保存轨迹及收敛统计。TrajectoryController 提供求解与规划。
PSOSolver7DOF 保留原求解接口。双臂实时参数集中在 dual_arm_control.py。
"""

import time
from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np

if __package__:
    from .arm4_models import arm_dofs, tcp_position, tcp_site
else:
    from arm4_models import arm_dofs, tcp_position, tcp_site
import mujoco


@dataclass
class TrajectoryPlanResult:
    """轨迹规划与逆解寻优结果数据结构"""
    success: bool
    trajectory_deg: np.ndarray          # 形状为 (N, nu) 的平滑路标点数组 (度)
    trajectory_rad: np.ndarray          # 形状为 (N, nu) 的平滑路标点数组 (弧度)
    target_q_deg: np.ndarray            # 目标收敛关节角 (度)
    target_q_rad: np.ndarray            # 目标收敛关节角 (弧度)
    terminal_error_m: float             # 末端理论几何残差 (米)
    iterations: int                     # 粒子群迭代代数
    elapsed_ms: float                   # 算法运算耗时 (毫秒)
    history: List[float]                # 适应度残差收敛历史曲线


class TrajectoryController:
    """
    7 自由度机械臂轨迹控制器
    整合了关节物理限位约束、PSO 全局逆解寻优与五次多项式平滑插值。
    """

    def __init__(self, model: mujoco.MjModel, ee_body_name: str = "joint7", *,
                 actuator_ids=None, ee_site_name=None):
        """
        :param model: MuJoCo MjModel 动力学模型实例
        :param ee_body_name: 机械臂末端执行器刚体名称 (默认 joint7)
        """
        self.model = model
        self.data = mujoco.MjData(model)
        joint_ids = (np.arange(arm_dofs(model)) if actuator_ids is None
                     else model.actuator_trnid[actuator_ids, 0])
        self.nu = len(joint_ids)
        self.qpos_ids = model.jnt_qposadr[joint_ids]
        self.dof_ids = model.jnt_dofadr[joint_ids]
        self.ee_site_id = (model.site(ee_site_name).id if ee_site_name is not None
                           else tcp_site(model) if ee_body_name == "joint7" else -1)

        # 1. 检索末端刚体编号
        try:
            self.ee_body_id = model.body(ee_body_name).id
        except Exception:
            self.ee_body_id = model.nbody - 1

        # model/data: 模型与独立的 FK 工作区。nu/qpos_ids/dof_ids: 臂轴数及地址。
        # ee_body_id/ee_site_id: 末端刚体与站点。q_min/max/range_*: 关节限位与行程。
        # v_max_rad: 粒子每代的搜索位移上限。
        self.set_joint_limits(*model.jnt_range[joint_ids].T.copy())

    def set_joint_limits(self, lower, upper):
        """Use a caller-validated joint range for FK, IK and particle step bounds."""
        self.q_min_rad, self.q_max_rad = lower, upper
        self.q_range_rad = self.q_max_rad - self.q_min_rad

        self.q_min_deg = np.rad2deg(self.q_min_rad)
        self.q_max_deg = np.rad2deg(self.q_max_rad)
        self.q_range_deg = self.q_max_deg - self.q_min_deg

        # 3. 搜索速度硬约束 (取全行程的 20%)
        self.v_max_rad = 0.20 * self.q_range_rad

    # --------------------------------------------------------------------------
    # 关节限位与安全校验接口
    # --------------------------------------------------------------------------
    def clamp_joints_rad(self, q_rad: np.ndarray) -> np.ndarray:
        """对输入的关节角度 (rad) 执行物理硬限位截断约束"""
        return np.clip(q_rad, self.q_min_rad, self.q_max_rad)

    def clamp_joints_deg(self, q_deg: np.ndarray) -> np.ndarray:
        """对输入的关节角度 (deg) 执行物理硬限位截断约束"""
        return np.clip(q_deg, self.q_min_deg, self.q_max_deg)

    def is_within_limits_deg(self, q_deg: np.ndarray, tol_deg: float = 1e-3) -> bool:
        """校验关节角度 (deg) 是否完全在物理安全限位以内"""
        return bool(np.all(q_deg >= (self.q_min_deg - tol_deg)) and np.all(q_deg <= (self.q_max_deg + tol_deg)))

    # --------------------------------------------------------------------------
    # 正运动学 (Forward Kinematics)
    # --------------------------------------------------------------------------
    def forward_kinematics(self, q_rad: np.ndarray) -> np.ndarray:
        """
        正运动学计算：输入关节角 q (rad)，输出末端执行器世界坐标 x_EE = (x, y, z)
        """
        q_clamped = self.clamp_joints_rad(q_rad)
        self.data.qpos[self.qpos_ids] = q_clamped
        mujoco.mj_kinematics(self.model, self.data)
        return np.copy(tcp_position(self.data, self.ee_body_id, self.ee_site_id))

    # --------------------------------------------------------------------------
    # 带限位全约束的 PSO 逆运动学全局寻优
    # --------------------------------------------------------------------------
    def solve_pso_ik(
        self,
        target_pos: np.ndarray,
        q_current_rad: Optional[np.ndarray] = None,
        n_particles: int = 60,
        max_iter: int = 100,
        tolerance: float = 0.001,
        w_start: float = 0.9,
        w_end: float = 0.4,
        c1: float = 2.0,
        c2: float = 2.0,
        w_reg: float = 0.004,
        *,
        warm_start=None,
        local_sigma=0.25,
        global_fraction=0.5,
        velocity_scale=1.0,
        distance_cost=None,
        extra_cost=None,
        cancel=None,
        converged=None,
    ) -> Tuple[np.ndarray, float, int, float, List[float]]:
        """
        粒子群逆运动学全流程约束寻优：
        1. 混合种群分布 (50% 全局均匀分布 + 50% 当前位姿高斯领域探索)；
        2. 动态线性递减惯性权重 w(k)；
        3. 粒子位置与速度全约束裁剪 (Velocity & Position Clamping)；
        4. 复合适应度函数 (末端欧式空间残差 + 关节位移正则化罚项)。
        工作台调用可在每代之间取消，并提供位姿代价及收敛判据。
        """
        t_start = time.perf_counter()

        particles = np.empty((n_particles, self.nu), dtype=np.float64)
        half = int(n_particles * global_fraction)

        # 种群前半段：全局空间均匀散布 (保证全局探索能力)
        particles[:half] = np.random.uniform(self.q_min_rad, self.q_max_rad, size=(half, self.nu))

        # 种群后半段：当前位姿局部高斯扰动 (保证收敛速度与构型平滑连续)
        if q_current_rad is not None:
            q_anchor = self.clamp_joints_rad(q_current_rad)
            center = q_anchor if warm_start is None else self.clamp_joints_rad(warm_start)
            noise = np.random.normal(0.0, local_sigma, size=(n_particles - half, self.nu))
            particles[half:] = self.clamp_joints_rad(center + noise)
            particles[0] = np.copy(q_anchor)
            if warm_start is not None:
                particles[min(1, n_particles - 1)] = center
        else:
            particles[half:] = np.random.uniform(self.q_min_rad, self.q_max_rad, size=(n_particles - half, self.nu))

        # 速度张量初始化
        velocities = np.zeros_like(particles)

        # 历史最优记录
        pbest_pos = np.copy(particles)
        pbest_fit = np.full(n_particles, np.inf, dtype=np.float64)

        gbest_pos = np.copy(particles[0])
        gbest_fit = np.inf
        gbest_dist = np.inf

        # 复合适应度评估函数
        def evaluate(q_vec: np.ndarray) -> Tuple[float, float]:
            self.data.qpos[self.qpos_ids] = q_vec
            mujoco.mj_kinematics(self.model, self.data)
            ee_p = tcp_position(self.data, self.ee_body_id, self.ee_site_id)
            dist = float(np.linalg.norm(ee_p - target_pos))
            cost = dist if distance_cost is None else distance_cost(dist)
            if extra_cost is not None:
                cost += extra_cost(self.data)
            if q_current_rad is not None:
                # 欧式空间几何残差 + 关节角变化范数正则项
                reg = w_reg * float(np.linalg.norm(q_vec - q_current_rad))
                return cost + reg, dist
            return cost, dist

        # 初始种群适应度评价
        for i in range(n_particles):
            fit, dist = evaluate(particles[i])
            pbest_fit[i] = fit
            if fit < gbest_fit:
                gbest_fit = fit
                gbest_dist = dist
                gbest_pos = np.copy(particles[i])

        history = [gbest_dist]
        converged_iter = 0
        min_generations = 1 if warm_start is None else 2

        # 迭代寻优主循环
        for it in range(max_iter):
            if cancel is not None and cancel():
                break
            if gbest_dist <= tolerance and it >= min_generations:
                if converged is None:
                    break
                self.data.qpos[self.qpos_ids] = gbest_pos
                mujoco.mj_kinematics(self.model, self.data)
                if converged(self.data):
                    break
            # 动态线性递减惯性权重
            w = w_start - (w_start - w_end) * (it / max_iter)
            r1 = np.random.rand(n_particles, self.nu)
            r2 = np.random.rand(n_particles, self.nu)

            # 速度更新与速度硬约束截断
            velocities = (
                w * velocities
                + c1 * r1 * (pbest_pos - particles)
                + c2 * r2 * (gbest_pos - particles)
            )
            velocities = np.clip(velocities, -self.v_max_rad, self.v_max_rad)

            # 位置更新与关节物理硬限位截断约束
            particles = self.clamp_joints_rad(particles + velocity_scale * velocities)

            # 评估新种群
            for i in range(n_particles):
                fit, dist = evaluate(particles[i])
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = np.copy(particles[i])
                    if fit < gbest_fit:
                        gbest_fit = fit
                        gbest_dist = dist
                        gbest_pos = np.copy(particles[i])

            history.append(gbest_dist)

            converged_iter = it + 1

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        gbest_pos = self.clamp_joints_rad(gbest_pos)
        return gbest_pos, gbest_dist, converged_iter, elapsed_ms, history

    # --------------------------------------------------------------------------
    # 五次多项式平滑轨迹规划算法 (Quintic Polynomial Trajectory)
    # --------------------------------------------------------------------------
    def plan_quintic_trajectory(
        self,
        q_start_deg: np.ndarray,
        q_end_deg: np.ndarray,
        duration: float = 2.0,
        control_hz: float = 100.0,
    ) -> np.ndarray:
        """
        生成满足 C^2 连续性的五次多项式平滑轨迹数组 (度)。
        起始与终末角速度为 0、角加速度为 0，彻底消除起止机械冲击与抖动。
        全流程对每个插值路标点实施关节限位约束安全裁剪。
        """
        # 起止位置严格限位安全截断
        q_start_safe = self.clamp_joints_deg(q_start_deg)
        q_end_safe = self.clamp_joints_deg(q_end_deg)

        steps = max(2, int(duration * control_hz))
        tau = np.linspace(0.0, 1.0, steps)

        # 五次多项式无量纲基函数: s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5
        s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)

        # 插值生成矩阵 (steps, nu)
        delta_q = (q_end_safe - q_start_safe)[None, :]
        raw_trajectory = q_start_safe[None, :] + s[:, None] * delta_q

        # 对全部插值点执行物理限位裁剪
        clamped_trajectory = np.clip(raw_trajectory, self.q_min_deg[None, :], self.q_max_deg[None, :])
        return clamped_trajectory

    # --------------------------------------------------------------------------
    # 一体化约束规划调度接口 (PSO-IK + 关节限位约束 + 平滑轨迹规划)
    # --------------------------------------------------------------------------
    def plan_pso_trajectory(
        self,
        target_pos: np.ndarray,
        q_current_deg: np.ndarray,
        duration: float = 2.0,
        control_hz: float = 50.0,
        n_particles: int = 60,
        max_iter: int = 100,
        tolerance: float = 0.001,
        w_reg: float = 0.004,
    ) -> TrajectoryPlanResult:
        """
        一键调用综合管道：
        接收笛卡尔目标世界坐标 [X, Y, Z] -> PSO 关节空间受限寻优 -> 约束裁剪 -> 五次多项式平滑插值
        """
        q_curr_deg_clamped = self.clamp_joints_deg(q_current_deg)
        q_curr_rad_clamped = np.deg2rad(q_curr_deg_clamped)

        # 1. PSO 逆运动学求解
        best_q_rad, best_dist, iters, elapsed_ms, hist = self.solve_pso_ik(
            target_pos=target_pos,
            q_current_rad=q_curr_rad_clamped,
            n_particles=n_particles,
            max_iter=max_iter,
            tolerance=tolerance,
            w_reg=w_reg,
        )

        best_q_deg = np.rad2deg(best_q_rad)
        best_q_deg = self.clamp_joints_deg(best_q_deg)

        # 2. 生成五次多项式平滑受限轨迹
        traj_deg = self.plan_quintic_trajectory(
            q_start_deg=q_curr_deg_clamped,
            q_end_deg=best_q_deg,
            duration=duration,
            control_hz=control_hz,
        )
        traj_rad = np.deg2rad(traj_deg)

        success = (best_dist <= 0.05)  # 5cm 容差内视为可达有效规划

        return TrajectoryPlanResult(
            success=success,
            trajectory_deg=traj_deg,
            trajectory_rad=traj_rad,
            target_q_deg=best_q_deg,
            target_q_rad=best_q_rad,
            terminal_error_m=best_dist,
            iterations=iters,
            elapsed_ms=elapsed_ms,
            history=hist,
        )

    def plan_joint_trajectory(
        self,
        q_start_deg: np.ndarray,
        q_end_deg: np.ndarray,
        duration: float = 2.0,
        control_hz: float = 50.0,
    ) -> np.ndarray:
        """从当前关节角度到目标关节角度的一体化限位平滑轨迹规划接口"""
        return self.plan_quintic_trajectory(
            q_start_deg=q_start_deg,
            q_end_deg=q_end_deg,
            duration=duration,
            control_hz=control_hz,
        )


# ==============================================================================
# 兼容性包装类与全局独立函数 (保持原有接口调用完全平滑过渡)
# ==============================================================================
class PSOSolver7DOF(TrajectoryController):
    """向后兼容原有 PSOSolver7DOF 类接口的封装"""
    def solve(self, *args, **kwargs):
        return self.solve_pso_ik(*args, **kwargs)


def quintic_trajectory(
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration: float = 2.0,
    control_hz: float = 100.0,
) -> np.ndarray:
    """向后兼容原有独立函数签名的五次多项式平滑轨迹规划"""
    steps = max(2, int(duration * control_hz))
    tau = np.linspace(0.0, 1.0, steps)
    s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
    return q_start[None, :] + s[:, None] * (q_end - q_start)[None, :]
