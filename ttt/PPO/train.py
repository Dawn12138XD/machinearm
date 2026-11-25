# -*- coding: utf-8 -*-
"""
PPO 强化学习训练主引擎 (支持断点续训/持续参数优化 + 实时可视化监控看板 + 3D渲染)
=================================================================================
核心特性：
  1. 默认自动加载上一次训练产出的最新权重 (latest_model.pt 或 best_model.pt)
  2. 继承优化器状态 (Adam 一阶动量与二阶方差)、累计步数、回合数与课程学习阶段
  3. 支持持续增量参数调优：每次训练在前序优化成果基础上继续收敛，避免从零试凑
  4. 实时可视化双通道：
     - 通道 A: 实时动态多曲线看板 (Matplotlib Live Dashboard)
     - 通道 B: MuJoCo 3D 物理渲染视窗 (--render 模式)
  5. 最优模型自动导出为标准 ONNX 格式 (checkpoints/actor.onnx)
数据流：回合重置并采样目标 -> MuJoCo 交互 -> RolloutBuffer -> PPO 更新 -> 检查点
LiveTrainingVisualizer：展示回合回报、距离、成功率和策略损失。
fixed_goal_count | 默认 0 | 范围 0–5 | --fixed-goal-count | 控制固定目标池大小
"""

import os
import sys
if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import time
import argparse
from collections import deque
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TTT_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if TTT_DIR not in sys.path:
    sys.path.insert(0, TTT_DIR)

from arm_env import ArmEnv, DEFAULT_DELTA_COEF, FIXED_TRAINING_GOALS
from arm4_models import VARIANTS, ppo_artifact_dir
from ppo_agent import PPOAgent, RolloutBuffer

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False


class LiveTrainingVisualizer:
    """
    强化学习训练实时可视化动态看板 (Live Matplotlib Dashboard)
    """
    def __init__(self, title: str = "MuJoCo 7-DOF PPO Training Live Telemetry"):
        plt.ion()
        self.fig, self.axs = plt.subplots(2, 2, figsize=(11, 7))
        self.fig.canvas.manager.set_window_title(title)
        self.fig.suptitle(title, fontsize=14, fontweight="bold")

        self.episodes = []
        self.rewards = []
        self.avg_rewards = []
        self.distances_mm = []
        self.avg_distances_mm = []
        self.success_rates = []
        self.policy_losses = []
        self.value_losses = []
        self.update_steps = []

        # 1. 回合累计奖励
        self.ax_rew = self.axs[0, 0]
        self.ax_rew.set_title("Episode Reward (Raw & Rolling Avg)", fontsize=11)
        self.ax_rew.set_xlabel("Cumulative Episode")
        self.ax_rew.set_ylabel("Reward")
        self.ax_rew.grid(True, linestyle="--", alpha=0.6)
        self.line_rew, = self.ax_rew.plot([], [], "b-", alpha=0.35, label="Raw Reward")
        self.line_avg_rew, = self.ax_rew.plot([], [], "b-", linewidth=2.0, label="Rolling Avg (20)")
        self.ax_rew.legend(loc="upper left", fontsize=9)

        # 2. 末端定位误差
        self.ax_dist = self.axs[0, 1]
        self.ax_dist.set_title("End-Effector Distance Error (mm)", fontsize=11)
        self.ax_dist.set_xlabel("Cumulative Episode")
        self.ax_dist.set_ylabel("Error (mm)")
        self.ax_dist.grid(True, linestyle="--", alpha=0.6)
        self.line_dist, = self.ax_dist.plot([], [], "r-", alpha=0.35, label="Final Error")
        self.line_avg_dist, = self.ax_dist.plot([], [], "r-", linewidth=2.0, label="Avg Error (20)")
        self.ax_dist.axhline(y=15.0, color="g", linestyle="--", linewidth=1.5, label="Goal Bound (15mm)")
        self.ax_dist.legend(loc="upper right", fontsize=9)

        # 3. 达标成功率
        self.ax_succ = self.axs[1, 0]
        self.ax_succ.set_title("Target Reaching Success Rate (%)", fontsize=11)
        self.ax_succ.set_xlabel("Cumulative Episode")
        self.ax_succ.set_ylabel("Success Rate (%)")
        self.ax_succ.set_ylim(-5, 105)
        self.ax_succ.grid(True, linestyle="--", alpha=0.6)
        self.line_succ, = self.ax_succ.plot([], [], "g-", linewidth=2.0, label="Success Rate")
        self.ax_succ.legend(loc="upper left", fontsize=9)

        # 4. 优化损失曲线 (升级双 Y 轴: 左轴 Value Loss, 右轴 Policy Loss，消除量纲挤压假死)
        self.ax_loss = self.axs[1, 1]
        self.ax_loss.set_title("PPO Optimization Losses (Dual-Axis)", fontsize=11)
        self.ax_loss.set_xlabel("PPO Updates")
        self.ax_loss.set_ylabel("Value Loss", color="teal")
        self.ax_loss.tick_params(axis="y", labelcolor="teal")
        self.ax_loss.grid(True, linestyle="--", alpha=0.6)
        self.line_vf, = self.ax_loss.plot([], [], "c-", linewidth=1.5, label="Value Loss")

        self.ax_loss_pi = self.ax_loss.twinx()
        self.ax_loss_pi.set_ylabel("Policy Loss", color="magenta")
        self.ax_loss_pi.tick_params(axis="y", labelcolor="magenta")
        self.line_pg, = self.ax_loss_pi.plot([], [], "m-", linewidth=1.5, label="Policy Loss")

        plt.tight_layout()
        plt.pause(0.05)

    def update_episode(self, ep: int, rew: float, dist_mm: float, success_rate: float):
        self.episodes.append(ep)
        self.rewards.append(rew)
        self.distances_mm.append(dist_mm)
        self.success_rates.append(success_rate)

        window = min(20, len(self.rewards))
        self.avg_rewards.append(float(np.mean(self.rewards[-window:])))
        self.avg_distances_mm.append(float(np.mean(self.distances_mm[-window:])))

        self.line_rew.set_data(self.episodes, self.rewards)
        self.line_avg_rew.set_data(self.episodes, self.avg_rewards)
        self.ax_rew.relim()
        self.ax_rew.autoscale_view()

        self.line_dist.set_data(self.episodes, self.distances_mm)
        self.line_avg_dist.set_data(self.episodes, self.avg_distances_mm)
        self.ax_dist.relim()
        self.ax_dist.autoscale_view()

        self.line_succ.set_data(self.episodes, self.success_rates)
        self.ax_succ.relim()
        self.ax_succ.autoscale_view()

        try:
            self.fig.canvas.draw_idle()
            plt.pause(0.001)
        except Exception:
            pass

    def update_losses(self, update_step: int, pg_loss: float, vf_loss: float):
        self.update_steps.append(update_step)
        self.policy_losses.append(pg_loss)
        self.value_losses.append(vf_loss)

        self.line_pg.set_data(self.update_steps, self.policy_losses)
        self.line_vf.set_data(self.update_steps, self.value_losses)
        self.ax_loss.relim()
        self.ax_loss.autoscale_view()
        if hasattr(self, "ax_loss_pi"):
            self.ax_loss_pi.relim()
            self.ax_loss_pi.autoscale_view()

        try:
            self.fig.canvas.draw_idle()
            plt.pause(0.001)
        except Exception:
            pass


@torch.no_grad()
def evaluate_fixed_goals(agent, args, writer, global_step):
    """用相同的种子和确定性策略评估各组训练结果。"""
    for sampling in ("local", "stage2"):
        env = ArmEnv(
            pose_mode=args.pose_mode, max_episode_steps=args.max_episode_steps,
            delta_q_max=args.delta_q_max, model_name=args.arm4_variant,
            target_sampling=sampling, reward_mode="distance",
        )
        outcomes = []
        try:
            for index in range(args.eval_episodes):
                obs, info = env.reset(seed=10_000 + index)
                initial_mm = info["dist_mm"]
                terminated = truncated = False
                while not (terminated or truncated):
                    state = torch.as_tensor(obs, dtype=torch.float32, device=agent.device)
                    action = agent.network.act_deterministic(state.unsqueeze(0))[0].cpu().numpy()
                    obs, _, terminated, truncated, info = env.step(action)
                outcomes.append((initial_mm, info["min_dist_mm"], info["dist_mm"], terminated))
        finally:
            env.close()

        results = np.asarray(outcomes)
        buckets = {"all": results, "under_100mm": results[results[:, 0] < 100],
                   "100_to_300mm": results[(results[:, 0] >= 100) & (results[:, 0] < 300)],
                   "300mm_and_over": results[results[:, 0] >= 300]}
        for label, rows in buckets.items():
            if len(rows) == 0:
                continue
            metrics = {
                "Episodes": len(rows),
                "SuccessRate_pct": 100 * rows[:, 3].mean(),
                "MinDistance_median_mm": np.median(rows[:, 1]),
                "FinalDistance_median_mm": np.median(rows[:, 2]),
                "FinalDistance_P90_mm": np.percentile(rows[:, 2], 90),
            }
            print(f"[Eval/{sampling}/{label}] " + " | ".join(
                f"{name}={value:.2f}" for name, value in metrics.items()
            ))
            if writer:
                for name, value in metrics.items():
                    writer.add_scalar(f"Eval/{sampling}/{label}/{name}", value, global_step)


def train(args):
    print("=" * 78)
    print("         MuJoCo 7-DOF 机械臂 PPO 强化学习训练引擎 (智能逆运动学与控制)         ")
    print("=" * 78)
    print(f" [运行模式]      : {'6-DOF 全位姿对齐模式' if args.pose_mode else '3-DOF 纯位置点位模式'}")
    print(f" [核心调参看板]  :")
    print(f"   -> 初始学习率 (lr)          : {args.lr:.2e}  (可在命令行通过 --lr 调整)")
    print(f"   -> 本次训练总步数 (total)   : {args.total_steps:,} 步 (可在命令行通过 --total_steps 调整)")
    print(f"   -> 单轮经验池量 (buffer)    : {args.buffer_size} 步")
    print(f"   -> 梯度更新轮数 (epochs)    : {args.update_epochs} 轮 (Mini-batch: {args.batch_size})")
    print(f"   -> 自适应退火 (Adaptive LR) : {'开启 (自动监测平台期停滞与反复横跳)' if args.adaptive_lr else '关闭'}")
    print(f" [断点续训策略]  : {'优先继承历史最优参数继续优化 (Resume Active)' if args.resume else '从零初始化全新训练 (From Scratch)'}")
    print(f" [3D 物理视窗]   : {'开启实时渲染' if args.render else '无头高频推演 (Headless Fast Mode)'}")
    print(f" [动态折线看板]  : {'开启实时折线可视化' if args.vis_plot else '关闭'}")
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[警告] 请求使用 CUDA 设备但未检测到可用 GPU，自动回退至 CPU")
        device_type = "cpu"
    elif args.device == "auto":
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_type = args.device

    device = torch.device(device_type)
    device_desc = f"CUDA GPU: {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "CPU 运算核心"
    print(f" [计算硬件] : {device_desc}")
    print("=" * 75 + "\n")

    # 1. 实例化强化学习环境
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = ArmEnv(
        pose_mode=args.pose_mode,
        render_mode="human" if args.render else "none",
        max_episode_steps=args.max_episode_steps,
        substeps=10,
        delta_q_max=args.delta_q_max,
        delta_coef=args.delta_coef,
        model_name=args.arm4_variant,
        target_sampling=args.target_sampling,
        reward_mode=args.reward_mode,
        fixed_goal_count=args.fixed_goal_count,
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # 2. 实例化 PPO 智能体与采样缓冲区
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        enable_adaptive_lr=args.adaptive_lr,
        device=device,
    )

    buffer = RolloutBuffer(
        buffer_size=args.buffer_size,
        state_dim=state_dim,
        action_dim=action_dim,
        device=agent.device,
    )

    # 3. 日志与权重目录
    log_dir = ppo_artifact_dir(CURRENT_DIR, "logs", args.arm4_variant)
    checkpoint_dir = ppo_artifact_dir(CURRENT_DIR, "checkpoints", args.arm4_variant)
    if args.fixed_goal_count or args.target_sampling != "curriculum" or args.reward_mode != "shaped":
        sampling_name = f"fixed{args.fixed_goal_count}" if args.fixed_goal_count else args.target_sampling
        run_name = f"{sampling_name}_{args.reward_mode}_seed{args.seed}"
        log_dir = os.path.join(log_dir, run_name)
        checkpoint_dir = os.path.join(checkpoint_dir, run_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    writer = SummaryWriter(log_dir) if HAS_TENSORBOARD else None
    visualizer = LiveTrainingVisualizer() if args.vis_plot else None

    # 4. 历史检查点检测与参数继承 (Auto-Resume)
    global_step = 0
    episode_num = 0
    best_avg_dist_mm = float("inf")
    recent_successes = deque(maxlen=20)
    recent_rewards = deque(maxlen=20)
    recent_dist_mm = deque(maxlen=20)
    curriculum_stage = 1

    resume_target_path = None
    if args.resume:
        candidates = []
        if args.load_path:
            candidates.append(args.load_path)
        candidates.extend([
            os.path.join(checkpoint_dir, "latest_model.pt"),
            os.path.join(checkpoint_dir, "best_model.pt"),
        ])
        for p in candidates:
            if os.path.exists(p):
                resume_target_path = p
                break

    if resume_target_path:
        print("+" + "-" * 73 + "+")
        print(f"| [★ 断点续训自动激活] 成功检索到历史检查点: {os.path.basename(resume_target_path):<32} |")
        extra_meta = agent.load(resume_target_path)
        global_step = int(extra_meta.get("global_step", 0))
        episode_num = int(extra_meta.get("episode_num", 0))
        best_avg_dist_mm = float(extra_meta.get("best_avg_dist_mm", float("inf")))
        curriculum_stage = int(extra_meta.get("curriculum_stage", 1))

        if "recent_dist_mm" in extra_meta and extra_meta["recent_dist_mm"]:
            recent_dist_mm.extend(extra_meta["recent_dist_mm"])
        if "recent_rewards" in extra_meta and extra_meta["recent_rewards"]:
            recent_rewards.extend(extra_meta["recent_rewards"])
        if extra_meta.get("success_metric") == "terminated" and extra_meta.get("recent_successes"):
            recent_successes.extend(extra_meta["recent_successes"])

        if not args.fixed_goal_count and args.target_sampling == "curriculum":
            env.set_curriculum_stage(curriculum_stage)
        print(f"| -> 历史累计交互: {global_step:8d} 步 | 历史累计回合: {episode_num:6d} 回合                    |")
        print(f"| -> 恢复课程难度: 阶段 {curriculum_stage}     | 历史最优误差: {best_avg_dist_mm:8.2f} mm                |")
        print("| -> 优化器动量与方差已 100% 恢复，将在已有参数基础上平滑持续优化！       |")

        # 智能死锁自愈机制：检测历史最优值是否为阶段 1 遗留的不可达超精指标，或学习率是否已被压死在下限
        current_lr = agent.get_lr()
        if (curriculum_stage >= 2 and best_avg_dist_mm < 35.0) or (current_lr <= 1.5e-5):
            print("| [★ 智能死锁修复] 检测到阶段 1 遗留指标 (23mm) 或学习率冻结 (1e-5)！         |")
            print(f"| -> 自动解除退火锁死：重置阶段基准并满血恢复学习率 lr: {current_lr:.1e} => {args.lr:.1e}     |")
            best_avg_dist_mm = float("inf")
            recent_dist_mm.clear()
            recent_rewards.clear()
            recent_successes.clear()
            agent.set_lr(args.lr)
            if hasattr(agent, "reset_scheduler"):
                agent.reset_scheduler(initial_lr=args.lr)

        print("+" + "-" * 73 + "+\n")
    else:
        print("[全新训练模式] 未找到历史权重文件或已指定全新启动，初始化全新网络参数。\n")

    # 5. 辅助保存函数 (带元信息与自动 ONNX 导出)
    def save_checkpoint(path: str, is_best: bool = False):
        meta = {
            "global_step": global_step,
            "episode_num": episode_num,
            "best_avg_dist_mm": best_avg_dist_mm,
            "curriculum_stage": env.curriculum_stage,
            "recent_dist_mm": list(recent_dist_mm),
            "recent_rewards": list(recent_rewards),
            "recent_successes": list(recent_successes),
            "pose_mode": args.pose_mode,
            "success_metric": "terminated",
            "target_sampling": args.target_sampling,
            "fixed_goal_count": args.fixed_goal_count,
            "reward_mode": args.reward_mode,
            "seed": args.seed,
            "timestamp": time.time(),
            "delta_coef": env.delta_coef,
            "arm4_variant": args.arm4_variant,
        }
        agent.save(path, extra_info=meta)
        if is_best:
            try:
                from export_onnx import export_onnx
                onnx_path = os.path.join(checkpoint_dir, "actor.onnx")
                export_onnx(path, onnx_path, state_dim=state_dim, action_dim=action_dim)
            except Exception:
                pass

    # 6. 本次训练计划与推进循环
    steps_this_session = 0
    target_session_steps = args.total_steps
    target_global_step = global_step + target_session_steps

    print(f" [本次推进规划] : 本轮新增训练 {target_session_steps} 步 (全局步数目标: {global_step} -> {target_global_step})\n")

    obs, info = env.reset(seed=args.seed)
    ep_reward = 0.0
    ep_reward_terms = {}
    ep_steps = 0
    update_count = 0
    start_time = time.time()

    try:
        while steps_this_session < target_session_steps:
            buffer.reset()

            # ------------------------------------------------------------------
            # Phase 1: 策略与环境交互采样 (Rollout Collection)
            # ------------------------------------------------------------------
            for _ in range(args.buffer_size):
                global_step += 1
                steps_this_session += 1
                ep_steps += 1

                action, log_prob, value = agent.select_action(obs)
                next_obs, reward, terminated, truncated, step_info = env.step(action)
                done = terminated or truncated

                timeout_value = 0.0
                if truncated and not terminated:
                    with torch.no_grad():
                        final_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=agent.device)
                        timeout_value = agent.network.get_value(final_obs.unsqueeze(0)).item()
                buffer.add(obs, action, reward, done, value, log_prob, timeout_value=timeout_value)

                obs = next_obs
                ep_reward += reward
                if writer:
                    for name, value in step_info["reward_terms"].items():
                        ep_reward_terms[name] = ep_reward_terms.get(name, 0.0) + value

                if done:
                    episode_num += 1
                    final_dist_mm = step_info.get("dist_mm", step_info["distance"] * 1000.0)
                    min_dist_mm = step_info.get("min_dist_mm", final_dist_mm)
                    is_succ = bool(terminated)

                    recent_successes.append(1.0 if is_succ else 0.0)
                    recent_rewards.append(ep_reward)
                    recent_dist_mm.append(final_dist_mm)

                    succ_rate = float(np.mean(recent_successes) * 100.0)
                    avg_rew = float(np.mean(recent_rewards))
                    avg_dist = float(np.mean(recent_dist_mm))

                    # 固定分布实验锁定阶段，课程模式仅根据驻留成功率升级。
                    stage = env.curriculum_stage
                    can_advance = (
                        not args.fixed_goal_count and args.target_sampling == "curriculum"
                        and len(recent_successes) == 20
                    )
                    if can_advance and succ_rate > 60.0 and stage == 1:
                        env.set_curriculum_stage(2)
                        best_avg_dist_mm = float("inf")
                        recent_dist_mm.clear()
                        recent_rewards.clear()
                        recent_successes.clear()
                        agent.set_lr(args.lr)
                        if hasattr(agent, "reset_scheduler"):
                            agent.reset_scheduler(initial_lr=args.lr)
                        print(f"\n[课程学习晋级] -> 突破阶段 1 局域空间 (平均误差 {avg_dist:.1f}mm)，晋级阶段 2 (前向半球灵巧域)！已自动重置历史最优基准并满血恢复学习率 lr={args.lr:.2e}")
                    elif can_advance and succ_rate > 75.0 and stage == 2:
                        env.set_curriculum_stage(3)
                        best_avg_dist_mm = float("inf")
                        recent_dist_mm.clear()
                        recent_rewards.clear()
                        recent_successes.clear()
                        agent.set_lr(args.lr)
                        if hasattr(agent, "reset_scheduler"):
                            agent.reset_scheduler(initial_lr=args.lr)
                        print(f"\n[课程学习晋级] -> 突破阶段 2 (平均误差 {avg_dist:.1f}mm)，晋级阶段 3 (全域随机极限空间)！已自动重置基准并恢复学习率 lr={args.lr:.2e}")

                    fps = int(steps_this_session / max(1e-3, time.time() - start_time))
                    status_str = "SUCCESS" if is_succ else "FAIL"
                    print(
                        f"Ep {episode_num:5d} | Step {global_step:7d} (+{steps_this_session}/{target_session_steps}) | "
                        f"Rew: {ep_reward:7.1f} (Avg: {avg_rew:7.1f}) | "
                        f"Dist: {final_dist_mm:5.1f}mm (Min: {min_dist_mm:5.1f}mm | Avg: {avg_dist:5.1f}mm) | "
                        f"Succ: {succ_rate:5.1f}% | Stage {stage} | "
                        f"[{status_str}] | {fps} FPS"
                    )

                    if writer:
                        writer.add_scalar("Rollout/Episode_Reward", ep_reward, global_step)
                        for name, total in ep_reward_terms.items():
                            writer.add_scalar(f"RewardTerms/{name}", total / ep_steps, global_step)
                        writer.add_scalar("Rollout/Final_Distance_mm", final_dist_mm, global_step)
                        writer.add_scalar("Rollout/Min_Distance_mm", min_dist_mm, global_step)
                        writer.add_scalar("Rollout/Success_Rate", succ_rate, global_step)
                        writer.add_scalar("Rollout/Curriculum_Stage", stage, global_step)

                    if visualizer:
                        visualizer.update_episode(episode_num, ep_reward, final_dist_mm, succ_rate)

                    # 刷新并持久化最优模型
                    if len(recent_dist_mm) >= 10 and avg_dist < best_avg_dist_mm:
                        best_avg_dist_mm = avg_dist
                        best_path = os.path.join(checkpoint_dir, "best_model.pt")
                        save_checkpoint(best_path, is_best=True)
                        print(f"  [★ 刷新最优模型] -> 平均定位误差刷新为 {best_avg_dist_mm:.1f}mm! 已存至 {best_path}")

                    # 每次有新成果，同步覆写保存 latest_model.pt 供下次随时无缝续训
                    latest_path = os.path.join(checkpoint_dir, "latest_model.pt")
                    save_checkpoint(latest_path, is_best=False)

                    obs, info = env.reset()
                    ep_reward = 0.0
                    ep_reward_terms.clear()
                    ep_steps = 0

                if steps_this_session >= target_session_steps:
                    break

            # ------------------------------------------------------------------
            # Phase 2: 优势估计与 PPO 策略更新
            # ------------------------------------------------------------------
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
                next_val = float(agent.network.get_value(obs_t).item())
            buffer.compute_returns_and_advantages(
                next_value=next_val,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
            )

            metrics = agent.update(
                buffer,
                batch_size=args.batch_size,
                update_epochs=args.update_epochs,
            )
            update_count += 1

            # 动态自适应学习率退火监测 (平台期停滞或横跳震荡自适应衰减)
            if hasattr(agent, "step_adaptive_lr") and len(recent_dist_mm) >= 5:
                current_lr, decay_reason = agent.step_adaptive_lr(float(np.mean(recent_dist_mm)))
                if decay_reason:
                    print(f"\n  [★ 学习率自适应退火] {decay_reason}")
                if writer:
                    writer.add_scalar("Train/Learning_Rate", current_lr, global_step)

            if writer:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)

            if visualizer:
                visualizer.update_losses(update_count, metrics["loss/policy"], metrics["loss/value"])

            # 定期归档快照
            if update_count % 10 == 0:
                ckpt_path = os.path.join(checkpoint_dir, f"model_step_{global_step}.pt")
                save_checkpoint(ckpt_path, is_best=False)

    except KeyboardInterrupt:
        print("\n[用户中断] 正在安全持久化当前训练所有参数与优化器状态...")

    # 保存最终最新参数
    final_path = os.path.join(checkpoint_dir, "latest_model.pt")
    save_checkpoint(final_path, is_best=False)
    print(f"\n[训练状态已保存] 当前参数与优化器动量已完整持久化至: {final_path}")
    print(f" -> 下次训练将自动从 Step {global_step} / Ep {episode_num} 处无缝加载并继续优化！")

    if args.eval_episodes and steps_this_session >= target_session_steps:
        evaluate_fixed_goals(agent, args, writer, global_step)
    if writer:
        writer.close()
    env.close()

    if visualizer:
        print("训练看板已完成绘制。关闭图表窗口即可结束进程。")
        plt.ioff()
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="MuJoCo 7-DOF Arm PPO Incremental Training")
    parser.add_argument("--total_steps", type=int, default=200000, help="本次训练步数 (默认 200,000)")
    parser.add_argument("--buffer_size", type=int, default=2048, help="PPO 单轮 Rollout 经验池大小 (默认 2048)")
    parser.add_argument("--batch_size", type=int, default=64, help="梯度下降 Mini-batch 批次大小 (默认 64)")
    parser.add_argument("--update_epochs", type=int, default=10, help="每轮 Rollout 梯度迭代轮数 (默认 10)")
    parser.add_argument("--lr", type=float, default=3e-4, help="优化器学习率 (默认 3e-4)")
    parser.add_argument("--gamma", type=float, default=0.99, help="折扣因子 (默认 0.99)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="GAE 衰减因子 (默认 0.95)")
    parser.add_argument("--clip_coef", type=float, default=0.20, help="PPO-Clip 截断系数 (默认 0.20)")
    parser.add_argument("--vf_coef", type=float, default=0.50, help="价值损失权重 (默认 0.50)")
    parser.add_argument("--ent_coef", type=float, default=0.01, help="策略熵正则系数 (默认 0.01)")
    parser.add_argument("--delta_q_max", type=float, default=0.05, help="单步最大关节增量 (rad, 默认 0.05)")
    parser.add_argument("--arm4-variant", choices=VARIANTS, default="arm4")
    parser.add_argument("--delta_coef", type=float, default=DEFAULT_DELTA_COEF,
                        help="Action difference penalty weight (default: %(default)s)")
    parser.add_argument("--max_episode_steps", type=int, default=200, help="单回合最大步数 (默认 200)")
    parser.add_argument("--pose_mode", action="store_true", help="开启 6-DOF 全位姿控制模式 (默认 3-DOF 纯位置)")
    parser.add_argument("--render", action="store_true", help="在训练期间开启 3D 物理渲染窗口")
    parser.add_argument("--vis_plot", action="store_true", default=True, help="开启 Matplotlib 实时学习曲线看板 (默认开启)")
    parser.add_argument("--no_vis", dest="vis_plot", action="store_false", help="关闭实时看板 (极速纯终端训练)")
    parser.add_argument("--resume", action="store_true", default=True, help="自动加载历史检查点继续优化 (默认开启)")
    parser.add_argument("--no_resume", "--from_scratch", dest="resume", action="store_false", help="强制从零初始化训练")
    parser.add_argument("--load_path", type=str, default="", help="手动指定加载的特定权重路径")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu", "auto"], help="训练计算设备 (默认 cuda，优先使用 RTX 3060 独显)")
    parser.add_argument("--no_adaptive_lr", dest="adaptive_lr", action="store_false", default=True, help="关闭自适应学习率退火 (默认开启)")

    parser.add_argument("--target-sampling", choices=("curriculum", "local", "stage2"), default="curriculum")
    parser.add_argument("--fixed-goal-count", type=int, choices=range(len(FIXED_TRAINING_GOALS) + 1),
                        default=0, help="0: use target-sampling; 1–5: uniformly sample from the first N fixed goals")
    parser.add_argument("--reward-mode", choices=("shaped", "distance"), default="shaped")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=0, help="训练后每个固定目标集的评估回合数")
    args = parser.parse_args()
    if args.eval_episodes < 0:
        parser.error("--eval-episodes must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
