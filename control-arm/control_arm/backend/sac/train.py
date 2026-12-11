# -*- coding: utf-8 -*-
"""
极简教学版 SAC 连续动作强化学习训练主程序 (RTX 3060 CUDA 加速)
================================================================
【教学逻辑】
  1. 初始化 7-DOF 机械臂环境 (ArmEnv) 与 SAC 智能体 (SACAgent)
  2. 交互收集真实动力学经验 (s, a, r, s', done) 并写入环形回放池
  3. 执行软贝尔曼更新：双 Q 评估 -> 重参数化策略优化 -> 自适应熵温调节 -> Polyak 软更新
  4. 默认无限制持续训练 (--total_steps 0)，按 Ctrl+C 随时保存最新与最优模型
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import time
import argparse
from pathlib import Path
from ...model import Scene
from ...policy import contract, read_checkpoint
from ..ppo.ppo_agent import AdaptiveLRScheduler
import numpy as np
import torch

from .arm_env import ArmEnv
from .sac_agent import SACAgent, ReplayBuffer


def train(args):
    print("=" * 65)
    print("       MuJoCo 7-DOF 机械臂 SAC 连续控制极简教学训练引擎       ")
    print("=" * 65)

    # 1. 硬件检测与 CUDA RTX 3060 自动绑定
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if device == "cpu":
        torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f" [计算设备] : {device.upper()}")
    if device == "cuda":
        print(f" [显卡型号] : {torch.cuda.get_device_name(0)}")
        print(f" [可用显存] : {round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)} GB")

    # 2. 实例化环境与 SAC 智能体
    env = ArmEnv(unified_constraints=True, max_episode_steps=args.max_episode_steps)
    deployment = contract(Scene("arm4"), "arm", "SAC")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = SACAgent(state_dim=state_dim, action_dim=action_dim, lr=args.lr, device=device)
    buffer = ReplayBuffer(state_dim=state_dim, action_dim=action_dim, capacity=args.buffer_size, device=device)

    # 3. 检查点配置
    ckpt_dir = str(Path(args.output).resolve())
    schedulers = [AdaptiveLRScheduler(optimizer, initial_lr=args.lr)
                  for optimizer in (agent.actor_opt, agent.critic_opt, agent.alpha_opt)]
    latest_ckpt = os.path.join(ckpt_dir, "latest_model.pt")
    best_ckpt = os.path.join(ckpt_dir, "best_model.pt")

    if args.resume and os.path.exists(latest_ckpt):
        resume_state = read_checkpoint(latest_ckpt)
        if resume_state.get("extra_info", {}).get("deployment_contract") != deployment:
            raise ValueError("Checkpoint deployment contract does not match this run")
        agent.load(latest_ckpt)
        print(f" [断点续训] 成功恢复历史模型权重: {latest_ckpt}")

    print("-" * 65)
    steps_desc = "无限制持续训练 (按 Ctrl+C 随时安全退出并保存)" if args.total_steps <= 0 else f"{args.total_steps} 步"
    print(f" [训练模式] : {steps_desc}")
    print(f" [批次大小] : {args.batch_size} | 学习率: {args.lr}")
    print("-" * 65)
    print()

    total_steps = 0
    episode_idx = 0
    best_dist_mm = float("inf")
    recent_rewards = []
    recent_dists = []

    try:
        while True:
            if args.total_steps > 0 and total_steps >= args.total_steps:
                print(f"\n[训练完成] 已达成指定训练步数: {args.total_steps}")
                break

            episode_idx += 1
            state, info = env.reset(seed=args.seed if episode_idx == 1 else None)
            ep_reward = 0.0
            ep_min_dist = float("inf")
            step_loss = {}

            while True:
                if args.stop_file and Path(args.stop_file).is_file():
                    raise KeyboardInterrupt
                total_steps += 1

                # 动作采样: 前期热身阶段随机采样，后续由高斯策略输出
                if total_steps < args.start_steps:
                    action = env.action_space.sample()
                else:
                    action = agent.select_action(state, evaluate=False)

                next_state, reward, term, trunc, step_info = env.step(action)
                ep_reward += reward

                dist_mm = step_info.get("dist_mm", 999.0)
                if dist_mm < ep_min_dist:
                    ep_min_dist = dist_mm

                # 存入经验回放池并推进一步
                buffer.push(state, action, reward, next_state, term and not trunc)
                state = next_state

                # 神经网络反向传播优化
                if total_steps >= args.start_steps and len(buffer) >= args.batch_size:
                    step_loss = agent.update(buffer, batch_size=args.batch_size)

                if term or trunc or (args.total_steps > 0 and total_steps >= args.total_steps):
                    break

            recent_rewards.append(ep_reward)
            recent_dists.append(ep_min_dist)
            if len(recent_rewards) > 20:
                recent_rewards.pop(0)
                recent_dists.pop(0)

            avg_reward = float(np.mean(recent_rewards))
            avg_dist = float(np.mean(recent_dists))
            if len(recent_dists) >= 5:
                _, decay_reason = schedulers[0].step(avg_dist)
                for scheduler in schedulers[1:]:
                    scheduler.step(avg_dist)
                if decay_reason:
                    print(f"[SAC LR] {decay_reason}")
            c_loss = step_loss.get("critic_loss", 0.0)

            # 终端进度单行打印
            print(
                f"[Ep {episode_idx:4d} | Step {total_steps:6d}] "
                f"Reward: {ep_reward:6.1f} (Avg: {avg_reward:6.1f}) | "
                f"Dist: {ep_min_dist:5.1f}mm (Avg: {avg_dist:5.1f}mm) | "
                f"Alpha: {agent.alpha:.3f} | "
                f"CriticLoss: {c_loss:.4f}"
            )

            # 定期保存与历史最优模型保存
            if episode_idx % args.save_interval == 0:
                agent.save(latest_ckpt, extra_info={"deployment_contract": deployment, "global_step": total_steps})

            if len(recent_dists) >= 10 and avg_dist < best_dist_mm:
                best_dist_mm = avg_dist
                agent.save(best_ckpt, extra_info={"deployment_contract": deployment, "global_step": total_steps})
                print(f" >>> [最优模型刷新] 历史平均误差达到新低: {best_dist_mm:.1f} mm! 已持久化至 best_model.pt")

    except KeyboardInterrupt:
        print("\n[捕获 Ctrl+C 中断信号] 正在安全归档模型...")
    finally:
        agent.save(latest_ckpt, extra_info={"deployment_contract": deployment, "global_step": total_steps})
        print(f" [已保存] 最新模型已存档至: {latest_ckpt}")
        env.close()
        print(" [完成] 训练安全退出。")


def main():
    parser = argparse.ArgumentParser(description="Minimal SAC Training for MuJoCo Arm")
    parser.add_argument("--total_steps", type=int, default=0, help="总训练步数 (0 表示无限制持续训练)")
    parser.add_argument("--start_steps", type=int, default=1000, help="初期随机探索步数")
    parser.add_argument("--batch_size", type=int, default=256, help="训练批次大小")
    parser.add_argument("--buffer_size", type=int, default=100000, help="经验回放池容量")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔回合")
    parser.add_argument("--resume", action="store_true", default=True, help="自动加载历史权重")

    parser.add_argument("--no_resume", dest="resume", action="store_false")
    parser.add_argument("--output", required=True)
    parser.add_argument("--stop-file", default="")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_episode_steps", type=int, default=200)
    args = parser.parse_args()
    if min(args.max_episode_steps, args.batch_size, args.save_interval) <= 0 or args.batch_size > args.buffer_size:
        parser.error("Invalid episode length, batch size, buffer size or save interval")
    train(args)


if __name__ == "__main__":
    main()
