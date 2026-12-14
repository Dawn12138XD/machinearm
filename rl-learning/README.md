# FetchReach 强化学习实验

双击 [start.bat](start.bat)。脚本使用已激活的 t88，或工程现有的 `D:\software\Anaconda\envs\t88\python.exe`。首次迁移时，用 t88 在本目录运行：

```powershell
python -m pip install --only-binary=:all: --no-deps --target .deps -r requirements.txt
```

依赖版本见 [requirements.txt](requirements.txt)。实验进程优先读取本地 `.deps`，因此可使用 Gymnasium 1.2.3 与 SB3 2.8.0，同时复用 t88 的 Python 3.11.17、MuJoCo 3.4.0、PyTorch 2.5.1+cu121、NumPy 和 Matplotlib。

| 菜单 | 操作 | 源码入口 |
| --- | --- | --- |
| 1 | 用随机初始化的 PPO 策略观察 5 个新目标 | [demo](experiment.py#L82)，`trained=False` |
| 2 | 新建运行，默认名字 `fetch`，默认训练 102400 步 | [train](experiment.py#L62)，`resume=False` |
| 3 | 从指定运行的 ZIP 继续训练，默认再训练 102400 步 | [train](experiment.py#L62)，`resume=True` |
| 4 | 加载指定运行的模型，观察 5 个新目标 | [demo](experiment.py#L82)，`trained=True` |
| 5 | 用 t88 的 Tk 打开 Matplotlib 曲线窗口并保存 PNG | [plot](experiment.py#L96) |
| 6 | 加载模型，测试 100 个独立目标 | [evaluate](experiment.py#L33)，由 `main` 调用 |
| Q | 退出 | [start.bat](start.bat) |

同名运行已经存在时，菜单 2 会提示错误。选择新名字可从头训练；选择菜单 3 则沿用现有模型和曲线。各运行的 `ppo.zip`、`metrics.csv`、`curves.png` 均保存在 `runs/<名字>/`。同一运行目录每次只打开一个训练进程。训练按完整采样批次更新，实际步数会向上取整到 2048 的倍数。继续训练保留参数、优化器状态和累计步数，并重新初始化环境回合。

## 环境和策略

[make_env](experiment.py#L22) 创建官方 `FetchReachDense-v4`。每回合重置后抽取一个新目标。观测是字典，包含 10 维 `observation`（夹爪位置、两指位置、夹爪线速度和两指速度（均乘以控制步时长））、3 维 `achieved_goal`（当前末端位置）和 3 维 `desired_goal`（目标位置）。两组位置坐标以米为单位。

动作是 `Box(-1, 1, (4,))`。前三维是笛卡尔位移指令，官方环境缩放后交给 MuJoCo。第四维是夹爪指令，在 FetchReach 中夹爪锁定。每步奖励为末端与目标欧氏距离的负值，距离严格小于 0.05 米时 `info["is_success"]` 为真。达到目标后仍继续，默认 50 步截断。对应官方源码 [Fetch 环境奖励、动作和观测](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/fetch/fetch_env.py)、[FetchReach 环境配置](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/v1.4.2/gymnasium_robotics/envs/fetch/reach.py)。

## 一次训练的数据流

1. [new_policy](experiment.py#L28) 用 SB3 的 `MultiInputPolicy` 接收字典观测，训练种子为 42。策略输出动作，Gymnasium Robotics 调用 MuJoCo 执行动作，并返回新观测、奖励、截断标记和成功标记。
2. [train](experiment.py#L62) 调用 SB3 的 `PPO.learn`。SB3 收集 2048 个交互样本后计算优势，并用标准 PPO 更新策略和值函数。每最多 10240 步保存一个最新 ZIP，模型保存后记录指标。
3. [record](experiment.py#L50) 使用独立验证环境和固定的 20 个种子（1000–1019），记录平均回合累计奖励、最后一步成功率及最后一步的平均欧氏误差。曲线的横轴是已经执行的训练交互步数。训练和评估均关闭实时渲染。
4. [evaluate](experiment.py#L33) 用不同的种子（20000–20099）测试确定性动作。菜单 1 使用未训练策略的随机动作采样，菜单 4 使用训练后策略的确定性动作。两项演示均开启 MuJoCo 窗口。

Gymnasium Robotics 提供机械臂、目标抽样、动作处理、奖励和成功判定。Stable-Baselines3 提供策略网络、PPO 更新和模型序列化。本项目提供菜单、训练循环、验证和测试区分、演示与曲线。学习 PPO 交互和更新可看 [SB3 OnPolicyAlgorithm](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/common/on_policy_algorithm.py) 与 [SB3 PPO](https://github.com/DLR-RM/stable-baselines3/blob/v2.8.0/stable_baselines3/ppo/ppo.py)。

同目录下也可用 t88 执行 `python experiment.py smoke` 检查环境，或用 `python experiment.py train --run trial --steps 2048` 进行短训练。各子命令和参数见 `python experiment.py --help`。

## 已完成的正式运行

已提供 `fetch` 运行。菜单 4、5、6 直接回车即可选中它。重新训练请用菜单 2 输入新名字。

102400 步模型在 100 个独立测试目标上的成功率为 100%，平均末端误差 9.9 mm，平均回合累计奖励 -0.677。同一测试集上，随机初始化的 PPO 以确定性动作评估时成功率为 1%，平均误差 148.2 mm。训练历史见 [CSV](runs/fetch/metrics.csv)，最终结果见 [曲线](runs/fetch/curves.png) 和 [测试输出](runs/fetch/test.txt)。这些产物保留在本机实验目录。

## 轨迹跟踪与反馈延迟诊断

在本目录用 t88 运行 `python -B tracking_diagnostic.py`。该案例复用仿真环境，使用笛卡尔比例控制器跟踪同一条平面参考轨迹。对照组使用当前末端反馈，故障组使用额外延迟 4 个控制步（160 ms）的反馈。两组使用同一初始位置、参考、增益和位移指令限幅。本案例为 MuJoCo 仿真验证。

程序打印三维跟踪误差的 RMSE、峰值和动作饱和步数，并在新目录 `runs/tracking-delay/` 保存 `tracking.csv` 和 `tracking.png`。CSV 记录每一步的参考位置、实际位置、控制器使用的反馈及其采样步、位移指令和误差。重复运行时用 `--output runs/tracking-delay-repeat` 指定新的目录。

| 定位 | 代码入口 | 输入与输出 |
| --- | --- | --- |
| 修改参考轨迹、增益或延迟 | [tracking_diagnostic.py](tracking_diagnostic.py) 的参数与 `track(env, delay_steps)` | 从 [make_env](experiment.py#L22) 获得仿真，每步根据参考与历史反馈计算指令，返回初始位置和逐步记录 |
| 查看诊断图或更换输出目录 | [tracking_diagnostic.py](tracking_diagnostic.py) 的 `plot(output, cases)` 与 `main()` | 配对逐步记录生成 CSV 和 PNG，误差使用当步执行后的实际位置 |
