"""双臂抓取演示视频录制工具：离屏渲染两段式 IK Reach + RL Grasp 轨迹并输出 MP4。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from .dual_arm_env import DualArmGraspEnv, PREGRASP_Z_OFFSET
from .ppo_shared import SharedPPOAgent


def record_video(
    *,
    checkpoint: str,
    out_path: str,
    stage: int = 2,
    episodes: int = 4,
    seed: int = 42,
    width: int = 960,
    height: int = 600,
    fps: int = 25,
) -> Path:
    """录制指定权重在给定课程阶段的多回合抓取视频。

    Args:
        checkpoint: Grasp 策略权重文件路径。
        out_path: 输出 MP4 文件路径。
        stage: 课程难度阶段（0 / 1 / 2）。
        episodes: 录制回合数。
        seed: 初始随机种子。
        width: 视频宽度（像素）。
        height: 视频高度（像素）。
        fps: 输出视频帧率。

    Returns:
        实际保存的 MP4 文件 Path 对象。
    """
    env = DualArmGraspEnv(stage=stage, phase="full", seed=seed)
    agent = SharedPPOAgent(obs_dim=env.obs_dim, action_dim=env.action_dim, device="cpu")
    agent.load(checkpoint)
    for net in agent.networks.values():
        net.eval()

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    renderer = mj.Renderer(env.model, height=height, width=width)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(env.model, cam)
    cam.lookat[:] = np.array([0.32, 0.0, 0.40], dtype=np.float64)
    cam.distance = 1.15
    cam.azimuth = 180.0
    cam.elevation = -34.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        renderer.close()
        raise RuntimeError(f"无法打开视频写入器: {out_file}")

    try:
        for ep in range(episodes):
            obs = env.reset(stage=stage)
            in_grasp = {"left": False, "right": False}
            done = False
            step_idx = 0
            info: dict = {}
            while not done:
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

                r_acts = env.compute_ik_reach_actions()
                g_acts, *_ = agent.act_pair(obs, deterministic=True)
                act_dict = {s: (g_acts[s] if in_grasp[s] else r_acts[s]) for s in ("left", "right")}
                side_phases = {s: ("grasp" if in_grasp[s] else "reach") for s in ("left", "right")}
                obs, _, done, info = env.step(act_dict, side_phases=side_phases)
                step_idx += 1

                renderer.update_scene(env.data, camera=cam)
                rgb = renderer.render()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                l_ok = "OK" if info.get("left_success", False) else ("GRASP" if in_grasp["left"] else "REACH")
                r_ok = "OK" if info.get("right_success", False) else ("GRASP" if in_grasp["right"] else "REACH")
                hud = f"Stage {stage} | Ep {ep + 1}/{episodes} | Step {step_idx} | L:{l_ok} R:{r_ok}"
                cv2.putText(bgr, hud, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 248, 255), 2, cv2.LINE_AA)
                writer.write(bgr)

            # 每回合结束多停 12 帧方便看清最终抓取/抬升结果
            for _ in range(12):
                writer.write(bgr)
            print(
                f"ep={ep + 1:02d} | left={info.get('left_success', False)} (lift={info.get('left_lift', 0.0):.3f}m) "
                f"| right={info.get('right_success', False)} (lift={info.get('right_lift', 0.0):.3f}m)"
            )
    finally:
        writer.release()
        renderer.close()

    print(f"视频已保存至: {out_file}")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="录制双臂抓取演示 MP4 视频")
    parser.add_argument("--checkpoint", type=str, default="dual_arm_grasp_rl/checkpoints/v3_merged_best.pt")
    parser.add_argument("--out", type=str, default="dual_arm_grasp_rl/videos/demo.mp4")
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    record_video(
        checkpoint=args.checkpoint,
        out_path=args.out,
        stage=args.stage,
        episodes=args.episodes,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
