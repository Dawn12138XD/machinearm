"""双臂对称共享 8 维 PPO 训练脚本（支持课程学习自动晋级与断点续训）。"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import torch

from .dual_arm_env import DualArmGraspEnv
from .ppo_shared import SharedPPOAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双臂任意点位抓取共享 PPO 训练")
    parser.add_argument("--total-steps", type=int, default=200_000, help="总环境交互步数")
    parser.add_argument("--buffer-steps", type=int, default=1024, help="每次 PPO 更新前采样的步数")
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1, 2], help="初始课程阶段")
    parser.add_argument("--phase", type=str, default="full", choices=["reach", "grasp", "full"], help="训练阶段模式")
    parser.add_argument("--max-steps", type=int, default=0, help="单回合最大步数 (0=按 phase 自动)")
    parser.add_argument("--auto-curriculum", action="store_true", default=True, help="是否自动晋级课程阶段")
    parser.add_argument("--promote-threshold", type=float, default=0.70, help="晋级所需单臂滑动成功率")
    parser.add_argument("--lr", type=float, default=3e-4, help="学习率")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save-dir", type=str, default="dual_arm_grasp_rl/checkpoints", help="模型保存目录")
    parser.add_argument("--resume", type=str, default="", help="断点续训权重路径")
    parser.add_argument("--residual-reach", action="store_true", help="启用 IK Base + 轻量 Residual PPO 训练 Reach")
    parser.add_argument("--residual-scale", type=float, default=0.25, help="Residual 动作缩放系数")
    parser.add_argument("--ik-handoff", action="store_true", help="方法 B：grasp 阶段从 1A 纯 IK 真实交接态起步微调")
    parser.add_argument("--progress-reward", action="store_true", help="启用单调过程打分 S(s) + 严格 PBRS 重塑奖励")
    parser.add_argument("--critic-warmup-steps", type=int, default=0, help="续训切换奖励时冻结 Actor 仅热身 Critic 的步数")
    parser.add_argument("--mix-stages", action="store_true", help="按 20%/30%/50% 混合采样 Stage 0/1/2 防止微调遗忘")
    parser.add_argument("--ent-coef", type=float, default=0.0005, help="PPO 熵正则系数（防熵坍塌可设为 0.002）")
    parser.add_argument("--kl-anchor-coef", type=float, default=0.0, help="相对起始策略的 KL Anchor 锚定惩罚系数（防策略漂移）")
    parser.add_argument("--min-logstd", type=float, default=-2.2, help="策略动作对数标准差下限（防熵坍塌至极小方差）")
    parser.add_argument("--train-sides", type=str, default="left,right", help="参与梯度更新的机械臂（如 'right' 冻结左臂只微调右臂）")
    parser.add_argument("--device", type=str, default="cpu", help="训练设备 (cpu 或 cuda)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    max_steps = args.max_steps if args.max_steps > 0 else (120 if args.phase == "reach" else (100 if args.phase == "grasp" else 200))
    env = DualArmGraspEnv(
        stage=args.stage,
        phase=args.phase,
        max_steps=max_steps,
        seed=args.seed,
        residual_reach=args.residual_reach,
        residual_scale=args.residual_scale,
        ik_handoff_reset=args.ik_handoff,
        progress_reward=args.progress_reward,
    )
    train_sides = tuple(s.strip() for s in args.train_sides.split(",") if s.strip())
    agent = SharedPPOAgent(
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        lr=args.lr,
        ent_coef=args.ent_coef,
        kl_anchor_coef=args.kl_anchor_coef,
        min_logstd=args.min_logstd,
        train_sides=train_sides,
        buffer_steps=args.buffer_steps,
        device=args.device,
    )
    if args.residual_reach and not args.resume:
        for net in agent.networks.values():
            torch.nn.init.constant_(net.actor_logstd, -2.0)

    start_step = 0
    if args.resume:
        meta = agent.load(args.resume)
        start_step = meta["total_steps"]
        env.set_stage(meta["stage"])
        if args.critic_warmup_steps > 0:
            agent.reset_critic()
        if args.kl_anchor_coef > 0.0:
            agent.snapshot_anchor()
        print(
            f"[续训] 已加载 {args.resume}, stage={env.stage}, total_steps={start_step}, "
            f"train_sides={agent.train_sides}, kl_anchor={args.kl_anchor_coef}, ent_coef={args.ent_coef}"
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    def _reset_env():
        if args.mix_stages:
            st = int(np.random.choice([0, 1, 2], p=[0.2, 0.3, 0.5]))
            return env.reset(stage=st)
        return env.reset()

    obs = _reset_env()
    ep_reward_l, ep_reward_r = 0.0, 0.0
    ep_rewards = deque(maxlen=50)
    left_successes = deque(maxlen=50)
    right_successes = deque(maxlen=50)
    best_success = -1.0
    t0 = time.perf_counter()

    step = start_step
    next_done = False
    while step < args.total_steps:
        for _ in range(args.buffer_steps):
            act_dict, obs_t, act_t, logprob_t, value_t = agent.act_pair(obs, deterministic=False)
            next_obs, rewards, done, info = env.step(act_dict)

            reward_lr = torch.tensor([rewards["left"], rewards["right"]], dtype=torch.float32, device=agent.device)
            done_val = 1.0 if done else 0.0
            done_lr = torch.tensor([done_val, done_val], dtype=torch.float32, device=agent.device)
            agent.buffer.add(obs_t, act_t, logprob_t, reward_lr, done_lr, value_t)

            ep_reward_l += rewards["left"]
            ep_reward_r += rewards["right"]
            obs = next_obs
            next_done = done
            step += 1

            if done:
                ep_rewards.append(0.5 * (ep_reward_l + ep_reward_r))
                left_successes.append(1.0 if info["left_success"] else 0.0)
                right_successes.append(1.0 if info["right_success"] else 0.0)
                ep_reward_l, ep_reward_r = 0.0, 0.0

                # 课程学习自动晋级检查：要求左右臂各自均达到阈值，防止单臂偏科提前晋级
                if (
                    args.auto_curriculum
                    and not args.mix_stages
                    and env.stage < 2
                    and len(left_successes) == left_successes.maxlen
                    and float(np.mean(left_successes)) >= args.promote_threshold
                    and float(np.mean(right_successes)) >= args.promote_threshold
                ):
                    env.set_stage(env.stage + 1)
                    left_successes.clear()
                    right_successes.clear()
                    best_success = 0.0
                    print(f"[课程晋级] step={step} -> 进入 Stage {env.stage}")

                obs = _reset_env()
                next_done = False

            if step >= args.total_steps:
                break

        if agent.buffer.ptr > 0:
            is_warmup = args.critic_warmup_steps > 0 and (step - start_step) <= args.critic_warmup_steps
            stats = agent.update(obs, next_done, freeze_actor=is_warmup)
            if is_warmup:
                stats["pg_loss"] = 0.0
            l_rate = float(np.mean(left_successes)) if left_successes else 0.0
            r_rate = float(np.mean(right_successes)) if right_successes else 0.0
            succ_rate = 0.5 * (l_rate + r_rate)
            sel_succ = (
                r_rate
                if agent.train_sides == ("right",)
                else (l_rate if agent.train_sides == ("left",) else succ_rate)
            )
            mean_rew = float(np.mean(ep_rewards)) if ep_rewards else 0.0
            fps = (step - start_step) / max(time.perf_counter() - t0, 1e-6)
            print(
                f"step={step:7d} | stage={env.stage} | fps={fps:6.1f} | "
                f"ep_rew={mean_rew:7.2f} | arm_succ={succ_rate*100:5.1f}% (L={l_rate*100:4.0f}% R={r_rate*100:4.0f}%) | "
                f"pg={stats['pg_loss']:+.4f} vf={stats['vf_loss']:.3f} ent={stats['entropy']:.2f} kl={stats['kl_anchor']:.4f}",
                flush=True,
            )
            with open(save_dir / "metrics.jsonl", "a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "step": step,
                            "stage": env.stage,
                            "fps": round(fps, 1),
                            "ep_rew": round(mean_rew, 3),
                            "arm_succ": round(succ_rate, 4),
                            "left_succ": round(l_rate, 4),
                            "right_succ": round(r_rate, 4),
                            "pg_loss": round(stats["pg_loss"], 5),
                            "vf_loss": round(stats["vf_loss"], 4),
                            "entropy": round(stats["entropy"], 4),
                            "kl_anchor": round(stats["kl_anchor"], 5),
                        }
                    )
                    + "\n"
                )

            prefix = (
                "residual_"
                if args.residual_reach
                else (
                    "pbrs_clean_"
                    if (args.ik_handoff and args.progress_reward and args.critic_warmup_steps > 0)
                    else ("pbrs_handoff_" if (args.ik_handoff and args.progress_reward) else ("handoff_" if args.ik_handoff else ""))
                )
            )
            latest_name = f"{prefix}latest_model.pt" if args.phase == "full" else f"{prefix}{args.phase}_model.pt"
            best_name = f"{prefix}best_model.pt" if args.phase == "full" else f"{prefix}best_{args.phase}_model.pt"
            agent.save(save_dir / latest_name, stage=env.stage, total_steps=step)
            if len(left_successes) >= 10 and sel_succ >= best_success:
                best_success = sel_succ
                agent.save(save_dir / best_name, stage=env.stage, total_steps=step)


if __name__ == "__main__":
    main()
