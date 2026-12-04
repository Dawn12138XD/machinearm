import argparse
import csv
import json
from contextlib import closing
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
ENV_ID = "FetchReachDense-v4"
TRAIN_SEED = 42
CURVE_SEED = 1000
TEST_SEED = 2000
DEMO_SEED = 3000
TRAIN_STEPS = 500_000
CONTINUE_STEPS = 100_000
EVAL_EVERY = 20_000
CURVE_EPISODES = 20
TEST_EPISODES = 100
METRICS = ("mean_reward", "success_rate", "mean_final_distance_m")


def make_env(render_mode=None):
    import gymnasium as gym
    import gymnasium_robotics
    import mujoco
    import numpy as np
    from gymnasium_robotics.utils import mujoco_utils

    # MuJoCo 4 enums on this runtime compare asymmetrically with NumPy integers.
    slide = mujoco.mjtJoint.mjJNT_SLIDE
    if np.int32(int(slide)) not in (slide,):
        class JointComparisonBindings:
            class mjtJoint:
                mjJNT_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
                mjJNT_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
                mjJNT_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
                mjJNT_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)

            def __getattr__(self, name):
                return getattr(mujoco, name)

        mujoco_utils.mujoco = JointComparisonBindings()

    if render_mode == "human" and mujoco.__version__.split(".")[0] == "4":
        from gymnasium.envs.mujoco import mujoco_rendering

        class CameraBindings:
            @staticmethod
            def mjv_moveCamera(model, action, dx, dy, scene, camera):
                mujoco.mjv_moveCamera(model, action, dx, dy, camera)

            def __getattr__(self, name):
                return getattr(mujoco, name)

        mujoco_rendering.mujoco = CameraBindings()

    gym.register_envs(gymnasium_robotics)
    return gym.make(ENV_ID, render_mode=render_mode)


def new_ppo(env, seed=TRAIN_SEED):
    from stable_baselines3 import PPO

    return PPO("MultiInputPolicy", env, device="cpu", seed=seed)


def load_model(run, env=None):
    from stable_baselines3 import PPO

    return PPO.load(run / "model.zip", env=env, device="cpu")


def distance(obs):
    import numpy as np

    return float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))


def check_environment(human=False):
    import mujoco
    import numpy as np

    with closing(make_env("human" if human else "rgb_array")) as env:
        obs, _ = env.reset(seed=DEMO_SEED)
        assert env.observation_space.contains(obs)
        initial_position = obs["achieved_goal"].copy()
        action = np.array([0.5, -0.25, 0.25, 0], dtype=np.float32)
        for step in range(env.spec.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert all(np.isfinite(value).all() for value in obs.values())
            assert np.isclose(reward, -distance(obs))
            assert bool(info["is_success"]) == (distance(obs) < 0.05)
            assert not terminated and truncated == (step == env.spec.max_episode_steps - 1)
            if step == 0:
                assert not np.allclose(obs["achieved_goal"], initial_position)
            action[:] = 0
        if not human:
            frame = env.render()
            assert frame.ndim == 3 and frame.shape[2] == 3 and frame.std() > 0
            print(f"RGB frame: {frame.shape}, {frame.dtype}")
        print(f"{ENV_ID}, MuJoCo {mujoco.__version__}: {step + 1} steps, "
              f"reward {reward:.4f}, distance {distance(obs):.4f} m, "
              f"success {bool(info['is_success'])}")


def run_episodes(model, env, episodes, seed, show=False):
    if show:
        import glfw

    results = []
    for episode in range(episodes):
        if show and episode and glfw.window_should_close(window):
            return results
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        if show:
            window = env.unwrapped.mujoco_renderer.viewer.window
            frame_time = 1 / env.metadata["render_fps"]
        terminated = truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            if show:
                if glfw.window_should_close(window):
                    return results
                start = perf_counter()
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if show:
                sleep(max(0, frame_time - (perf_counter() - start)))
        result = (total_reward, bool(info["is_success"]), distance(obs))
        results.append(result)
        if show:
            print(f"回合 {episode + 1} | 回报 {result[0]:.3f} | "
                  f"成功 {result[1]} | 最终距离 {result[2]:.4f} m", flush=True)
    return results


def summarize(results):
    import numpy as np

    return dict(zip(METRICS, map(float, np.mean(results, axis=0))))


def demo(trained=False, name=None, episodes=5):
    with closing(make_env("human")) as env:
        model = load_model(find_run(name)) if trained else new_ppo(env)
        run_episodes(model, env, episodes, DEMO_SEED, show=True)


def find_run(name=None):
    if name and (Path(name).name != name or name in (".", "..")):
        raise ValueError("--run 需要 runs 下的实验目录名。")
    candidates = [RUNS / name] if name else sorted(RUNS.glob("*"), reverse=True)
    for run in candidates:
        if (run / "model.zip").is_file():
            return run
    raise FileNotFoundError("找不到训练模型。请先训练，或用 --run 指定已有实验。")


def read_metrics(run):
    path = run / "metrics.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def record_checkpoint(model, env, run):
    steps = model.num_timesteps
    metrics = summarize(run_episodes(model, env, CURVE_EPISODES, CURVE_SEED))
    rows = [row for row in read_metrics(run) if int(row["steps"]) < steps]
    rows.append({"steps": steps, **metrics})

    model.save(run / "model.tmp.zip")
    (run / "model.tmp.zip").replace(run / "model.zip")
    with (run / "metrics.tmp.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("steps", *METRICS))
        writer.writeheader()
        writer.writerows(rows)
    (run / "metrics.tmp.csv").replace(run / "metrics.csv")
    print(f"{steps:>8,} 步 | 回报 {metrics['mean_reward']:.3f} | "
          f"成功率 {metrics['success_rate']:.1%} | "
          f"最终距离 {metrics['mean_final_distance_m']:.4f} m", flush=True)


def train(steps, resume=False, name=None):
    import torch
    from stable_baselines3.common.callbacks import BaseCallback

    class CheckpointCallback(BaseCallback):
        def _on_rollout_start(self):
            # Rollout start sees the policy updated by the preceding PPO iteration.
            if self.num_timesteps - self.last_checkpoint >= EVAL_EVERY:
                self.save_checkpoint()

        def _on_step(self):
            return True

        def _on_training_end(self):
            self.save_checkpoint()

        def save_checkpoint(self):
            record_checkpoint(self.model, eval_env, run)
            self.last_checkpoint = self.num_timesteps

    torch.set_num_threads(1)
    with closing(make_env()) as env, closing(make_env()) as eval_env:
        if resume:
            run = find_run(name)
            model = load_model(run, env=env)
            # Use a different random stream after each process restart.
            model.set_random_seed(model.seed + model.num_timesteps)
        else:
            run = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            run.mkdir(parents=True)
            model = new_ppo(env)
        print(f"实验目录 {run}", flush=True)
        rows = read_metrics(run)
        if not rows or int(rows[-1]["steps"]) != model.num_timesteps:
            record_checkpoint(model, eval_env, run)
        callback = CheckpointCallback()
        callback.last_checkpoint = model.num_timesteps
        try:
            model.learn(total_timesteps=steps, reset_num_timesteps=not resume, callback=callback)
        except KeyboardInterrupt:
            print("训练已中断，保留最近一次完成的检查点。")
        plot_curves(run, show=False)


def plot_curves(run, show=True):
    rows = read_metrics(run)
    if not rows:
        raise FileNotFoundError(f"没有训练曲线记录：{run / 'metrics.csv'}")
    steps = [int(row["steps"]) for row in rows]
    if show:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8, 8), layout="constrained")
    else:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(8, 8), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    labels = ("Mean episode return", "Final success (%)", "Mean final distance (m)")
    for ax, key, label in zip(axes, METRICS, labels):
        scale = 100 if key == "success_rate" else 1
        ax.plot(steps, [float(row[key]) * scale for row in rows], marker="o")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[1].set_ylim(-3, 103)
    axes[-1].set_xlabel("Training environment steps")
    fig.savefig(run / "curves.png", dpi=150)
    if show:
        plt.show()
        plt.close(fig)


def test_policy(run, episodes):
    import numpy as np

    model = load_model(run)
    with closing(make_env()) as env:
        untrained = new_ppo(env, seed=model.seed)
        baseline = summarize(run_episodes(untrained, env, episodes, TEST_SEED))
        results = run_episodes(model, env, episodes, TEST_SEED)
    report = {
        "steps": model.num_timesteps, "episodes": episodes, "seed": TEST_SEED,
        "untrained": baseline, "trained": summarize(results),
        "trained_final_distance_std_m": float(np.std([row[2] for row in results])),
    }
    output = json.dumps(report, indent=2)
    (run / "test.json").write_text(output + "\n", encoding="utf-8")
    print(output)


def menu():
    choices = {
        "1": lambda: demo(),
        "2": lambda: train(TRAIN_STEPS),
        "3": lambda: train(CONTINUE_STEPS, resume=True),
        "4": lambda: demo(trained=True),
        "5": lambda: plot_curves(find_run()),
        "6": lambda: test_policy(find_run(), TEST_EPISODES),
    }
    while True:
        print("\n1：观察训练前的机械臂\n2：开始 PPO 训练\n3：继续已有训练\n"
              "4：观察训练后的机械臂\n5：查看训练曲线\n6：测试策略性能\nQ：退出")
        try:
            choice = input("请选择：").strip().upper()
            if choice == "Q":
                return
            if choice in choices:
                choices[choice]()
            else:
                print("请输入 1–6 或 Q。")
        except (EOFError, KeyboardInterrupt):
            return
        except (ImportError, FileNotFoundError, ValueError) as exc:
            print(exc)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("请指定正整数。")
    return number


def main():
    parser = argparse.ArgumentParser(description="FetchReach 稠密奖励 PPO 实验")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check").add_argument("--human", action="store_true")
    for command, steps in (("train", TRAIN_STEPS), ("resume", CONTINUE_STEPS)):
        sub = commands.add_parser(command)
        sub.add_argument("--steps", type=positive_int, default=steps)
        if command == "resume":
            sub.add_argument("--run")
    pre = commands.add_parser("demo-before")
    pre.add_argument("--episodes", type=positive_int, default=5)
    post = commands.add_parser("demo-after")
    post.add_argument("--episodes", type=positive_int, default=5)
    plot = commands.add_parser("plot")
    plot.add_argument("--save-only", action="store_true")
    test = commands.add_parser("test")
    test.add_argument("--episodes", type=positive_int, default=TEST_EPISODES)
    for sub in (post, plot, test):
        sub.add_argument("--run")

    args = parser.parse_args()
    if args.command == "check":
        check_environment(args.human)
    elif args.command == "train":
        train(args.steps)
    elif args.command == "resume":
        train(args.steps, resume=True, name=args.run)
    elif args.command == "demo-before":
        demo(episodes=args.episodes)
    elif args.command == "demo-after":
        demo(trained=True, name=args.run, episodes=args.episodes)
    elif args.command == "plot":
        plot_curves(find_run(args.run), show=not args.save_only)
    elif args.command == "test":
        test_policy(find_run(args.run), args.episodes)
    else:
        menu()


if __name__ == "__main__":
    main()
