# -*- coding: utf-8 -*-
"""
==============================================================================
               MuJoCo 7-DOF SAC 3D 物理推断与交互评估系统 (Interactive 3D Evaluation)
==============================================================================
【系统架构与交互数据流】 (Architecture & Dataflow Pipeline):

    +-------------------------------------------------------------------------+
    |                        3D Viewer 交互与目标更新                          |
    |  - 鼠标交互: 按住 [Ctrl + 鼠标右键] 拖拽目标红球 (读取 viewer.perturb.refpos)|
    |  - 键盘微调: [I/K] X轴  [J/L] Y轴  [U/O] Z轴  [R/Space] 随机  [H] 原点  |
    |                                   |                                     |
    |                                   v                                     |
    |                     工作空间安全限幅与位姿同步                           |
    |         clamped_pos = clip(pos, [-0.75, -0.75, 0.08], [0.75, 0.75, 0.95])|
    |         model.body("target_point").pos = clamped_pos -> mj_forward()   |
    |                                   |                                     |
    |                                   v                                     |
    |                       状态观测与策略前向推断                             |
    |       obs = [q_norm, qvel_norm, ee_pos, target_pos, delta_p, dist, act] |
    |             action = actor.act_deterministic(obs) (50Hz 闭环)           |
    |                                   |                                     |
    |                                   v                                     |
    |                       MuJoCo 动力学推进与画面渲染                        |
    |       500Hz 隐式欧拉积分 (10 substeps) -> 末端位姿与误差计算 -> viewer.sync()|
    +-------------------------------------------------------------------------+

【核心超参数与交互全局速查表】 (Master Hyperparameters & Control Keycodes):
+--------------------+----------------+--------------------+-------------------------------------------+
| 参数 / 按键名称    | 默认值 / 键码  | 作用维度 / 范围    | 物理意义与交互功能说明                    |
+--------------------+----------------+--------------------+-------------------------------------------+
| Workspace X Bounds | [-0.75, +0.75] | X 方向有效工作半径 | 限制目标红球前后可达极限，避免奇异死区    |
| Workspace Y Bounds | [-0.75, +0.75] | Y 方向有效工作半径 | 限制目标红球左右可达极限，防止穿透立柱    |
| Workspace Z Bounds | [+0.08, +0.95] | Z 方向垂直高度空间 | 限制目标红球离地安全高度，杜绝底座碰撞    |
| Key [I] / [K]      | 73 / 75        | X 轴微调 +/- 3cm   | 键盘步进向前 / 向后移动目标小球           |
| Key [J] / [L]      | 74 / 76        | Y 轴微调 +/- 3cm   | 键盘步进向左 / 向右移动目标小球           |
| Key [U] / [O]      | 85 / 79        | Z 轴微调 +/- 3cm   | 键盘步进向上 / 向下移动目标小球           |
| Key [R] / [Space]  | 82 / 32        | 随机工作空间取样   | 瞬发随机新目标点，测试策略大范围快速收敛  |
| Key [H] / [0]      | 72 / 48        | 复位至初始基准点   | 重设目标小球至默认坐标 [0.35, 0.00, 0.55] |
| Key [T]            | 84             | 鼠标焦点重绑定     | 一键重新锁定扰动焦点至目标红球            |
| Mouse [Ctrl+Right] | N/A            | 三维空间连续拖拽   | 原生 3D 鼠标拖拽目标小球，实时闭环伺服    |
| Control Frequency  | 50 Hz          | 每步 20 ms (dt)    | 策略网络与动力学高频同步闭环节拍          |
+--------------------+----------------+--------------------+-------------------------------------------+
"""

import os
import sys

# 智能终端字符集自动对齐 (解决 Windows CMD / PowerShell 中文字符问号与乱码问题)
if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import time
import argparse
import numpy as np
import torch
import mujoco
import mujoco.viewer

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TTT_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if TTT_DIR not in sys.path:
    sys.path.insert(0, TTT_DIR)

from arm_env import ArmEnv
from sac_agent import SACAgent


def make_key_callback(env, viewer_holder):
    """创建键盘交互回调函数，支持键盘实时微调或重置目标红球三维坐标"""
    def key_callback(keycode: int):
        delta = 0.03
        new_p = np.copy(env.target_pos)
        updated = False

        if keycode in (ord("I"), ord("i")):
            new_p[0] += delta
            updated = True
        elif keycode in (ord("K"), ord("k")):
            new_p[0] -= delta
            updated = True
        elif keycode in (ord("J"), ord("j")):
            new_p[1] += delta
            updated = True
        elif keycode in (ord("L"), ord("l")):
            new_p[1] -= delta
            updated = True
        elif keycode in (ord("U"), ord("u")):
            new_p[2] += delta
            updated = True
        elif keycode in (ord("O"), ord("o")):
            new_p[2] -= delta
            updated = True
        elif keycode in (ord("R"), ord("r"), 32):  # 'R' 或空格键
            r = float(np.random.uniform(0.28, 0.45))
            yaw = float(np.deg2rad(np.random.uniform(-45.0, 45.0)))
            new_p = np.array([r * np.cos(yaw), r * np.sin(yaw), np.random.uniform(0.38, 0.65)])
            updated = True
        elif keycode in (ord("H"), ord("h"), ord("0")):
            new_p = np.copy(env.simulator.DEFAULT_TARGET_POS)
            updated = True
        elif keycode in (ord("T"), ord("t")):
            viewer = viewer_holder[0]
            if viewer is not None:
                viewer.perturb.select = env.target_body_id
                viewer.perturb.refpos[:] = env.target_pos
                print("\n[交互提示] 鼠标焦点已重新锁定至目标红球 (target_point)。")

        if updated:
            clamped = np.array([
                float(np.clip(new_p[0], -0.75, 0.75)),
                float(np.clip(new_p[1], -0.75, 0.75)),
                float(np.clip(new_p[2], 0.08, 0.95)),
            ], dtype=np.float64)
            env.target_pos[:] = clamped
            env.simulator.target_pos[:] = clamped
            env.model.body("target_point").pos[:] = clamped
            env.simulator.model.body("target_point").pos[:] = clamped
            viewer = viewer_holder[0]
            if viewer is not None:
                viewer.perturb.refpos[:] = clamped
                viewer.perturb.select = env.target_body_id
            mujoco.mj_forward(env.model, env.data)
            print(f"\n[键盘目标微调] 目标新位置 -> X: {clamped[0]:.2f}m, Y: {clamped[1]:.2f}m, Z: {clamped[2]:.2f}m")

    return key_callback


def main():
    parser = argparse.ArgumentParser(description="Test SAC Policy in 3D Viewer")
    parser.add_argument("--model", type=str, default="", help="模型权重路径 (*.pt)")
    args = parser.parse_args()

    model_path = args.model
    if not model_path:
        best_p = os.path.join(CURRENT_DIR, "checkpoints", "best_model.pt")
        latest_p = os.path.join(CURRENT_DIR, "checkpoints", "latest_model.pt")
        model_path = best_p if os.path.exists(best_p) else latest_p

    print("=" * 70)
    print("      MuJoCo 7-DOF 机械臂 SAC 策略 3D 交互推断与跟随系统启动      ")
    print("=" * 70)
    print(f" [模型权重] : {model_path}")
    print(" [交互说明] : ")
    print("   1. 【鼠标拖拽】按住 Ctrl + 鼠标右键 任意拖拽目标红球 (已默认预聚焦)")
    print("   2. 【键盘调节】I/K (X轴前后)  J/L (Y轴左右)  U/O (Z轴上下)")
    print("   3. 【泛化测试】按 [Space] 或 [R] 随机取样新目标点，测试大范围动态跟随")
    print("   4. 【基准复位】按 [H] 或 [0] 恢复初始默认目标 [0.35, 0.00, 0.55]")
    print("   5. 【焦点重绑】按 [T] 键可随时将鼠标扰动焦点重新锁定至目标红球")
    print("=" * 70 + "\n")

    env = ArmEnv(render_mode="none")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    agent = SACAgent(state_dim=state_dim, action_dim=action_dim, device=device)

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"成功加载策略网络权重: {model_path}")
    else:
        print("[提示] 未找到预训练权重，将使用随机初始策略演示。")

    obs, _ = env.reset()
    viewer_holder = [None]
    key_cb = make_key_callback(env, viewer_holder)

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_cb) as viewer:
        viewer_holder[0] = viewer
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        viewer.cam.distance = 2.2
        viewer.cam.elevation = -25.0
        viewer.cam.azimuth = 135.0

        # 核心关键：预先将鼠标扰动焦点绑定到目标红球上，用户无需费力双击小球即可直接 Ctrl + 右键拖拽
        viewer.perturb.select = env.target_body_id
        viewer.perturb.refpos[:] = env.target_pos

        step_count = 0
        last_t = time.time()
        print("3D 交互视窗已就绪，正在以 50Hz 执行闭环跟随...\n")

        while viewer.is_running():
            t0 = time.time()

            # 1. 鼠标三维空间拖拽交互检测与坐标同步 (修复 static body 无法扰动的物理机理)
            is_dragging = (viewer.perturb.active != 0)
            if is_dragging and viewer.perturb.select == env.target_body_id:
                dragged_p = np.copy(viewer.perturb.refpos)
                clamped_p = np.array([
                    float(np.clip(dragged_p[0], -0.75, 0.75)),
                    float(np.clip(dragged_p[1], -0.75, 0.75)),
                    float(np.clip(dragged_p[2], 0.08, 0.95)),
                ], dtype=np.float64)

                env.target_pos[:] = clamped_p
                env.simulator.target_pos[:] = clamped_p
                env.model.body("target_point").pos[:] = clamped_p
                env.simulator.model.body("target_point").pos[:] = clamped_p
                viewer.perturb.refpos[:] = clamped_p
                mujoco.mj_forward(env.model, env.data)

            # 2. 策略网络推断确定性动作并执行仿真步进
            action = agent.select_action(obs, evaluate=True)
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1

            # 3. 避免交互模式下周期重置阻断连续推断 (交互模式下持续追踪)
            if env.cur_step >= env.max_episode_steps:
                env.cur_step = 0

            viewer.sync()

            # 4. 终端状态平滑回显 (每 0.2 秒刷新一次)
            now = time.time()
            if now - last_t > 0.2:
                ee_p = env.data.xpos[env.ee_body_id]
                t_p = env.target_pos
                d_mm = info["dist_mm"]
                tag = "【已达标】" if d_mm < 15.0 else "【追赶中】"
                print(
                    f"\r >> 步数: {step_count:6d} | 误差: {d_mm:5.1f} mm {tag} | "
                    f"末端: [{ee_p[0]:.2f}, {ee_p[1]:.2f}, {ee_p[2]:.2f}] | "
                    f"目标: [{t_p[0]:.2f}, {t_p[1]:.2f}, {t_p[2]:.2f}]   ",
                    end="",
                    flush=True,
                )
                last_t = now

                # 实时同步 3D 视窗左上角 HUD 文字提示
                viewer.set_texts([
                    (
                        mujoco.mjtFontScale.mjFONTSCALE_150,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "[SAC 3D Follower] MuJoCo 7-DOF Robotic Arm",
                        f"Target: [{t_p[0]:.2f}, {t_p[1]:.2f}, {t_p[2]:.2f}] | "
                        f"EE: [{ee_p[0]:.2f}, {ee_p[1]:.2f}, {ee_p[2]:.2f}] | Error: {d_mm:.1f} mm\n"
                        "Controls: Ctrl+Right Drag | [I/K] X  [J/L] Y  [U/O] Z | [R/Space] Random | [H] Home | [T] Refocus",
                    )
                ])

            dt = 0.02 - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)

    env.close()
    print("\n3D 交互视窗已退出。")


if __name__ == "__main__":
    main()