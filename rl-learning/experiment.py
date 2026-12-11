"""FetchReach 实验入口。环境交互使用 Gymnasium，策略训练与存盘使用 SB3。"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))

import gymnasium as gym
import gymnasium_robotics
import numpy as np
import torch
from stable_baselines3 import PPO

ENV_ID = "FetchReachDense-v4"
ROLLOUT = 2048
FIELDS = ("steps", "reward", "success_rate", "final_distance_m")


def make_env(render_mode=None):
    """创建独立的官方稠密奖励环境，可选 human 或 rgb_array 渲染。"""
    gym.register_envs(gymnasium_robotics)
    return gym.make(ENV_ID, render_mode=render_mode)


def new_policy(env):
    """创建随机初始化的字典观测 PPO 策略，使用 CPU 和固定训练种子。"""
    return PPO("MultiInputPolicy", env, seed=42, device="cpu", n_steps=ROLLOUT)


def evaluate(model, env, episodes, seed, deterministic=True):
    """使用独立环境运行完整回合，返回平均累计奖励、回合末成功率和平均末端误差（米）。"""
    results = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + episode)
        total = 0.0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        distance = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
        results.append((total, info["is_success"], distance))
    return tuple(np.mean(results, axis=0))


def record(run, model, env):
    """记录固定验证目标上的指标，横轴为 PPO 累计环境交互步数。"""
    values = (model.num_timesteps, *evaluate(model, env, 20, 1000))
    path = run / "metrics.csv"
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(FIELDS)
        writer.writerow(values)
    print(dict(zip(FIELDS, values)), flush=True)


def train(run, steps, resume):
    """按批采样和更新 PPO，每批完成后保存 ZIP 并记录独立验证指标。"""
    checkpoint = run / "ppo.zip"
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    with make_env() as env, make_env() as validation:
        model = PPO.load(checkpoint, env=env, device="cpu") if resume else new_policy(env)
        if not resume:
            record(run, model, validation)
        target = model.num_timesteps + steps
        while model.num_timesteps < target:
            batch = min(5 * ROLLOUT, target - model.num_timesteps)
            model.learn(total_timesteps=batch, reset_num_timesteps=False)
            model.save(run / "ppo.pending.zip")
            (run / "ppo.pending.zip").replace(checkpoint)
            record(run, model, validation)


def demo(run, trained, episodes):
    """以人眼可观察的速度播放随机目标回合，可用 Ctrl+C 返回菜单。"""
    with make_env("human") as env:
        model = PPO.load(run / "ppo.zip", device="cpu") if trained else new_policy(env)
        for _ in range(episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=trained)
                obs, _, terminated, truncated, _ = env.step(action)
                time.sleep(1 / env.metadata["render_fps"])
                done = terminated or truncated


def plot(run, show):
    """从 CSV 生成三条按累计交互步数绘制的曲线，并保存 PNG。"""
    import matplotlib
    matplotlib.use("TkAgg" if show else "Agg")
    import matplotlib.pyplot as plt

    with (run / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    steps = [int(row["steps"]) for row in rows]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 8), layout="constrained")
    for axis, field, label in zip(axes, FIELDS[1:], ("Episode return", "Success rate (%)", "Final distance (m)")):
        scale = 100 if field == "success_rate" else 1
        axis.plot(steps, [float(row[field]) * scale for row in rows], marker="o")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("Training steps")
    fig.savefig(run / "curves.png", dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def smoke():
    """核验官方环境的初始化、动作、奖励、回合长度和 RGB 渲染。"""
    with make_env("rgb_array") as env:
        obs, _ = env.reset(seed=81)
        assert env.observation_space.contains(obs)
        for step in range(50):
            obs, reward, terminated, truncated, info = env.step(
                np.array([0.2, -0.1, 0.3, 0], dtype=np.float32)
            )
            distance = np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
            assert np.isclose(reward, -distance)
            assert bool(info["is_success"]) == (distance < 0.05)
            assert not terminated and truncated == (step == 49)
        frame = env.render()
        assert frame.ndim == 3 and frame.shape[-1] == 3 and np.ptp(frame) > 0
        print(env.observation_space, env.action_space, frame.shape, "OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "before", "train", "resume", "after", "plot", "test"))
    parser.add_argument("--run", default="fetch", help="Run folder name under runs/")
    parser.add_argument("--steps", type=int, default=102400)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--save-only", action="store_true")
    args = parser.parse_args()
    if Path(args.run).name != args.run or not args.run or args.run in (".", "..") or ":" in args.run:
        parser.error("--run must be a folder name")
    if args.steps <= 0 or (args.episodes is not None and args.episodes <= 0):
        parser.error("steps and episodes must be positive")
    run = ROOT / "runs" / args.run
    torch.set_num_threads(1)
    if args.command == "smoke":
        smoke()
    elif args.command in ("before", "after"):
        demo(run, args.command == "after", args.episodes or 5)
    elif args.command in ("train", "resume"):
        train(run, args.steps, args.command == "resume")
    elif args.command == "plot":
        plot(run, not args.save_only)
    else:
        model = PPO.load(run / "ppo.zip", device="cpu")
        with make_env() as env:
            reward, success, error = evaluate(model, env, args.episodes or 100, 20000)
        print(f"Steps: {model.num_timesteps} | Return: {reward:.3f} | Success: {success:.1%} | Final error: {error:.4f} m")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.")
