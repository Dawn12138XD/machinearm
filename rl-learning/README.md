# FetchReach 强化学习实验

在 MuJoCo 中观察 Fetch 机械臂，用 Stable-Baselines3 的标准 PPO 学习把末端移到随机三维目标。实验使用官方 `FetchReachDense-v4`。

## 安装与运行

本实验复用 Mac 本机的 `program/mujoco`。从本目录运行以下命令，先核对版本和解析计划，再安装缺失依赖。安装器固定已装包版本，并检查原有 MuJoCo 可以导入。

```sh
../../mujoco/bin/python -B install_deps.py
../../mujoco/bin/python -B install_deps.py --apply
./start.command check
```

双击 Finder 中的 [`start.command`](start.command) 或在终端运行 `./start.command` 打开菜单。如已把 MuJoCo 安装在其他 Mac 路径，可设置 `MUJOCO_PYTHON` 指向其解释器。

| 菜单 | 操作 | 对应命令 |
| --- | --- | --- |
| 1 | 用未训练的 PPO 展示 5 个随机目标 | `./start.command demo-before` |
| 2 | 新建实验，训练至少 50 万环境步 | `./start.command train` |
| 3 | 载入最近实验，追加至少 10 万环境步 | `./start.command resume` |
| 4 | 用训练模型在 MuJoCo 窗口展示同一批目标 | `./start.command demo-after` |
| 5 | 打开最近实验的训练曲线 | `./start.command plot` |
| 6 | 在独立环境测 100 回合，并与未训练策略对照 | `./start.command test` |
| Q | 退出 | |

`check` 验证初始化、动作、回合截断、奖励、成功标记和 RGB 帧。`check --human` 会打开 MuJoCo 窗口。先用 `./start.command train --steps 2048` 做短测，再执行 `./start.command resume --steps 2048`、`./start.command plot --save-only` 和 `./start.command test --episodes 10` 检查输出。也可以给演示指定 `--episodes`。继续训练、训练后演示、画图和评估都支持 `--run <实验目录名>`。

每次新训练在 `runs/` 下创建目录。训练默认关闭渲染。PPO 按完整 rollout 更新参数，每批默认采集 2,048 步，实际步数会向上补齐。训练每约 2 万步以及结束时保存一次 `model.zip` 和 `metrics.csv`，并在结束时生成 `curves.png`。按 Ctrl+C 会保留上次检查点，继续训练会载入策略和优化器，开始新的 rollout，并累计训练步数。独立测试写入 `test.json`。

## FetchReach 的输入与输出

| 项目 | 含义 |
| --- | --- |
| `observation` `(10,)` | 末端三维位置、两个夹爪指的位置、末端三维线速度和两个指的速度。速度分量已乘控制步时长。 |
| `achieved_goal` / `desired_goal` | 各为 `(3,)`，分别是当前末端位置与目标位置，单位为米。每次重置在初始末端位置附近为三个坐标独立采样 ±0.15 m 的偏移。 |
| 动作 `Box(-1, 1, (4,), float32)` | 前三项为末端 `x/y/z` 位移指令，环境乘以 0.05 m。第 4 项是夹爪通道，在 Reach 中夹爪锁定。 |
| 稠密奖励与成功 | 每步奖励为 `-‖achieved_goal - desired_goal‖₂`。距离严格小于 0.05 m 时 `info["is_success"]` 为真。达到目标后仍继续控制。环境默认在第 50 步由 `TimeLimit` 截断。 |

曲线的横轴为累计训练环境步数。每次记录用相同的 20 个目标评估确定性策略，统计回合累计奖励的均值、以最后一步为准的成功率和平均末端距离。最终测试换用另一组目标，报告相同指标及末端误差标准差。第 0 步用于对照初始策略。

## 跟着代码读一遍训练

环境 `reset()` 产生观测字典 → `MultiInputPolicy` 读取观测并采样动作 → FetchReach 将动作应用到 MuJoCo，每步推进 20 个物理子步 → 环境返回新观测、奖励和截断标记 → SB3 存入 rollout buffer 并计算优势 → 标准 PPO 更新策略和价值网络 → 项目定期用独立环境测量并保存模型、曲线。

| 职责 | 源码入口 |
| --- | --- |
| 本项目的菜单、命令、建环境 | [`experiment.py`](experiment.py) 的 `main()`、`menu()` 和 `make_env()` |
| 本项目的训练、断点续训、曲线 | [`experiment.py`](experiment.py) 的 `new_ppo()`、`train()`、`record_checkpoint()` 和 `plot_curves()` |
| 本项目的环境检查、演示、独立测试 | [`experiment.py`](experiment.py) 的 `check_environment()`、`demo()`、`run_episodes()` 和 `test_policy()` |
| 本项目的依赖预检 | [`install_deps.py`](install_deps.py) 的 `main()`，入口版本在 [`requirements.txt`](requirements.txt) |
| Gymnasium Robotics 的模型、动作、观测、奖励及成功 | [`reach.py` 的 `MujocoFetchReachEnv`](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/fetch/reach.py#L10)、[`fetch_env.py` 的 `compute_reward()`、`_set_action()`、`_get_obs()`、`_is_success()`](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/fetch/fetch_env.py#L69)、[`robot_env.py` 的 `step()`](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/robot_env.py#L107) |
| SB3 的 rollout 采样、PPO 更新与存档 | [`on_policy_algorithm.py` 的 `collect_rollouts()`](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/common/on_policy_algorithm.py#L162)、[`ppo.py` 的 `PPO.train()`](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/ppo/ppo.py#L174)、[`base_class.py` 的 `save()`、`load()`](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/common/base_class.py#L752) |

上游文档可查阅 [Farama FetchReach](https://robotics.farama.org/envs/fetch/reach/) 和 [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html)。

## Mac 兼容性

本机使用 Python 3.14.6、MuJoCo 4.0.1、NumPy 2.5.5、Gymnasium 1.2.3、Gymnasium Robotics 1.4.2、Stable-Baselines3 2.7.1 和 PyTorch 2.15.0。针对 MuJoCo 4 枚举与 NumPy 整数的反向比较，`make_env()` 在当前实验进程内统一关节类型的比较值，并适配 MuJoCo 4 的相机控制调用。已安装库和物理模型文件保持原状。
