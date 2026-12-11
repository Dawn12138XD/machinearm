"""双臂任意点位抓取策略评估与原生 MuJoCo 可视化回放脚本。"""

from __future__ import annotations

import argparse
import time

import mujoco.viewer
import numpy as np

from .dual_arm_env import DualArmGraspEnv, PREGRASP_Z_OFFSET
from .ppo_shared import SharedPPOAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双臂抓取策略评估与回放")
    parser.add_argument("--checkpoint", type=str, default="dual_arm_grasp_rl/checkpoints/best_model.pt")
    parser.add_argument("--reach-checkpoint", type=str, default="", help="两阶段模式下的 Reach 权重路径")
    parser.add_argument("--grasp-checkpoint", type=str, default="", help="两阶段模式下的 Grasp 权重路径")
    parser.add_argument(
        "--reach-mode",
        type=str,
        default="rl",
        choices=["rl", "ik", "residual"],
        help="Reach 控制模式: rl=纯RL, ik=纯物理有界IK(1A), residual=IK+残差PPO",
    )
    parser.add_argument("--residual-scale", type=float, default=0.25, help="residual 模式下残差动作缩放系数")
    parser.add_argument("--reach-only", action="store_true", help="仅评估 Reach 阶段成功率")
    parser.add_argument("--stage", type=int, default=2, choices=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--render", action="store_true", help="打开原生 MuJoCo 3D 视口回放")
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    phase = "reach" if args.reach_only else "full"
    env = DualArmGraspEnv(
        stage=args.stage,
        phase=phase,
        max_steps=120 if args.reach_only else 200,
        seed=args.seed,
        residual_reach=(args.reach_mode == "residual"),
        residual_scale=args.residual_scale,
    )
    two_stage = (not args.reach_only) and bool(args.grasp_checkpoint) and (
        args.reach_mode in ("ik", "residual") or bool(args.reach_checkpoint)
    )
    reach_agent = None
    grasp_agent = None
    agent = None

    if args.reach_only:
        if args.reach_mode in ("rl", "residual"):
            reach_agent = SharedPPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, device="cpu")
            reach_agent.load(args.reach_checkpoint)
            for net in reach_agent.networks.values():
                net.eval()
    elif two_stage:
        if args.reach_mode in ("rl", "residual"):
            reach_agent = SharedPPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, device="cpu")
            reach_agent.load(args.reach_checkpoint)
            for net in reach_agent.networks.values():
                net.eval()
        grasp_agent = SharedPPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, device="cpu")
        grasp_agent.load(args.grasp_checkpoint)
        for net in grasp_agent.networks.values():
            net.eval()
    else:
        agent = SharedPPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, device="cpu")
        agent.load(args.checkpoint)
        for net in agent.networks.values():
            net.eval()

    left_ok, right_ok, both_ok = 0, 0, 0

    def run_episodes(viewer=None) -> None:
        nonlocal left_ok, right_ok, both_ok
        for ep in range(args.episodes):
            obs = env.reset(stage=args.stage)
            in_grasp = {"left": False, "right": False}
            done = False
            info = {}
            while not done:
                if viewer is not None and not viewer.is_running():
                    return
                if args.reach_only:
                    if args.reach_mode == "ik":
                        r_acts = env.compute_ik_reach_actions()
                    else:
                        r_acts, *_ = reach_agent.act_pair(obs, deterministic=True)
                    obs, _, done, info = env.step(r_acts, side_phases={"left": "reach", "right": "reach"})
                elif two_stage:
                    for side in ("left", "right"):
                        tip = env.data.site_xpos[env._tip_site_id[side]]
                        obj = env.data.xpos[env._obj_body_id[side]]
                        pre_dist = float(np.linalg.norm((obj + np.array([0.0, 0.0, PREGRASP_Z_OFFSET])) - tip))
                        dist = float(np.linalg.norm(obj - tip))
                        align = max(0.0, float(-env.data.xmat[env._j7_body_id[side]].reshape(3, 3)[2, 0]))
                        f_hit, m_hit = env._inspect_pad_contacts()[side]
                        if not in_grasp[side] and pre_dist < 0.024 and align > 0.90:
                            in_grasp[side] = True
                        elif in_grasp[side] and dist > 0.080 and not (f_hit or m_hit):
                            in_grasp[side] = False
                    if args.reach_mode == "ik":
                        r_acts = env.compute_ik_reach_actions()
                    else:
                        r_acts, *_ = reach_agent.act_pair(obs, deterministic=True)
                    g_acts, *_ = grasp_agent.act_pair(obs, deterministic=True)
                    act_dict = {}
                    side_phases = {}
                    for side in ("left", "right"):
                        if in_grasp[side]:
                            act_dict[side] = g_acts[side]
                            side_phases[side] = "grasp"
                        else:
                            act_dict[side] = r_acts[side]
                            side_phases[side] = "reach"
                    obs, _, done, info = env.step(act_dict, side_phases=side_phases)
                else:
                    act_dict, *_ = agent.act_pair(obs, deterministic=True)
                    obs, _, done, info = env.step(act_dict)
                if viewer is not None:
                    viewer.sync()
                    time.sleep(0.02)
            l_s = bool(info.get("left_success", False))
            r_s = bool(info.get("right_success", False))
            left_ok += int(l_s)
            right_ok += int(r_s)
            both_ok += int(l_s and r_s)
            print(
                f"ep={ep+1:02d} | left={l_s} (lift={info.get('left_lift', 0):.3f}m) | "
                f"right={r_s} (lift={info.get('right_lift', 0):.3f}m)"
            )

    if args.render:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            run_episodes(viewer)
    else:
        run_episodes(None)

    n = max(args.episodes, 1)
    print(
        f"\n[评估汇总 stage={args.stage}] 左臂成功率={left_ok/n*100:.1f}%, "
        f"右臂成功率={right_ok/n*100:.1f}%, 双臂同时成功={both_ok/n*100:.1f}%"
    )


if __name__ == "__main__":
    main()
