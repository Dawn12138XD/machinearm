"""左臂自模仿筛选强化（Self-Imitation Learning, SIL）蒸馏脚本。

原因：
    arm4 夹爪为单侧固定指+单侧活动指的非对称手型，左右臂安装同一款手爪导致任务空间 Y=0 镜像
    会反转固定指/活动指的相对推进方向（实测右->左镜像蒸馏左臂降至 0.0%）。
    因此改用左臂自身策略（开启随机探索噪声）在 Stage 0/1/2 上采集真实高抬升成功轨迹，
    仅保留 left_success=True 的黄金样本对左臂 Actor 做轻量自模仿巩固，并与最强右臂合并。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .dual_arm_env import DualArmGraspEnv
from .ppo_shared import SharedPPOAgent


def collect_self_imitation_demos(
    left_ckpt: str,
    episodes: int = 240,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """用左臂策略开启轻度探索采样，收集左臂真实抓起成功的黄金轨迹 (obs_left, act_left)。"""
    env = DualArmGraspEnv(stage=2, phase="grasp", ik_handoff_reset=True, seed=seed)
    agent = SharedPPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, device="cpu")
    agent.load(left_ckpt)
    for net in agent.networks.values():
        net.eval()

    all_obs: List[np.ndarray] = []
    all_acts: List[np.ndarray] = []
    succ_cnt = 0

    for ep in range(episodes):
        st = int(np.random.choice([0, 1, 2], p=[0.20, 0.30, 0.50]))
        obs = env.reset(stage=st)
        ep_obs: List[np.ndarray] = []
        ep_acts: List[np.ndarray] = []
        max_lift = 0.0
        done = False
        info = {}

        for _ in range(100):
            # 以探索采样收集超过确定性上限的高分轨迹
            acts, *_ = agent.act_pair(obs, deterministic=False)
            a_l = np.clip(acts["left"], -1.0, 1.0)
            ep_obs.append(obs["left"].copy())
            ep_acts.append(a_l.copy())
            obs, _, done, info = env.step({"left": a_l, "right": acts["right"]})
            max_lift = max(max_lift, float(info.get("left_lift", 0.0)))
            if bool(info.get("left_success", False)) and max_lift >= 0.08:
                break
            if done:
                break

        if bool(info.get("left_success", False)):
            succ_cnt += 1
            all_obs.extend(ep_obs)
            all_acts.extend(ep_acts)

        if (ep + 1) % 40 == 0:
            print(f"[SIL采集] ep={ep+1}/{episodes} | 左臂成功={succ_cnt} | 样本步数={len(all_obs)}", flush=True)

    return np.asarray(all_obs, dtype=np.float32), np.asarray(all_acts, dtype=np.float32), succ_cnt


def finetune_left_sil(
    left_base_ckpt: str,
    right_best_ckpt: str,
    out_ckpt: str,
    obs_arr: np.ndarray,
    act_arr: np.ndarray,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 5e-5,
) -> None:
    """用左臂黄金轨迹对左臂 Actor 做温和自模仿更新，并合并最强右臂权重。"""
    agent = SharedPPOAgent(obs_dim=obs_arr.shape[1], action_dim=act_arr.shape[1], device="cpu")
    meta = agent.load(left_base_ckpt)

    right_agent = SharedPPOAgent(obs_dim=obs_arr.shape[1], action_dim=act_arr.shape[1], device="cpu")
    right_agent.load(right_best_ckpt)
    agent.networks["right"].load_state_dict(right_agent.networks["right"].state_dict())

    net_l = agent.networks["left"]
    # 锚定原始参数防止过拟合灾难遗忘
    with torch.no_grad():
        anchor_params = [p.clone().detach() for p in net_l.actor.parameters()]

    net_l.train()
    opt = torch.optim.Adam(net_l.actor.parameters(), lr=lr)
    obs_t = torch.as_tensor(obs_arr, dtype=torch.float32)
    act_t = torch.as_tensor(act_arr, dtype=torch.float32)
    n = obs_t.shape[0]

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = net_l.actor(obs_t[idx])
            bc_loss = F.mse_loss(pred, act_t[idx])
            reg_loss = sum(F.mse_loss(p, a) for p, a in zip(net_l.actor.parameters(), anchor_params))
            loss = bc_loss + 0.05 * reg_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_l.actor.parameters(), 1.0)
            opt.step()
            losses.append(float(bc_loss.item()))
        if ep in (1, 10, 20, epochs):
            print(f"[SIL训练] epoch={ep:02d}/{epochs} | bc_mse={np.mean(losses):.5f}", flush=True)

    Path(out_ckpt).parent.mkdir(parents=True, exist_ok=True)
    agent.save(out_ckpt, stage=meta["stage"], total_steps=meta["total_steps"])
    print(f"[保存] 已导出 SIL 合并权重: {out_ckpt}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="左臂自模仿筛选强化 (SIL) + 最强右臂合并")
    parser.add_argument("--left-base", type=str, default="dual_arm_grasp_rl/checkpoints_v2/pbrs_clean_grasp_model.pt")
    parser.add_argument("--right-best", type=str, default="dual_arm_grasp_rl/checkpoints/handoff_merged_best.pt")
    parser.add_argument("--out", type=str, default="dual_arm_grasp_rl/checkpoints_v2/sil_merged_best.pt")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    np.random.seed(2026)
    torch.manual_seed(2026)
    obs_arr, act_arr, succ_cnt = collect_self_imitation_demos(args.left_base, episodes=args.episodes)
    if len(obs_arr) == 0:
        raise RuntimeError("未采集到左臂成功轨迹。")
    print(f"[SIL采集完成] 共 {succ_cnt}/{args.episodes} 条左臂黄金轨迹 ({len(obs_arr)} 步)")
    finetune_left_sil(args.left_base, args.right_best, args.out, obs_arr, act_arr, epochs=args.epochs)


if __name__ == "__main__":
    main()
