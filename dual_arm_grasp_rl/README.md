# 双臂任意点位抓取强化学习仿真 (`dual_arm_grasp_rl`)

基于 `ttt/upper_body.xml` 与 `control-arm/models/arm4/arm4_final_gripper.xml` 构建的双臂独立抓取仿真环境，采用**可变高度支撑面（真实重力接触 + 3 阶段课程学习）**、**左右臂独立 `ActorCritic(37 -> 8)` 策略网络**以及**两阶段解耦控制（`Reach` 预抓取定位 + `Grasp&Lift` 夹取抬升）**。

## 目录结构

| 文件 | 职责 |
| :--- | :--- |
| [scene_builder.py](scene_builder.py) | 使用 `MjSpec` 装配双臂、补充夹爪物理碰撞垫（`pad_fixed` / `pad_moving`）、构建主工作台、左右可变高度支撑台（`mocap` 动态调高）与自由方块 |
| [dual_arm_env.py](dual_arm_env.py) | 双臂抓取 RL 环境：支持 `phase="reach" / "grasp" / "full"` 与每臂独立 `side_phases` 控制、37 维归一化观测、8 维动作及 3 阶段课程范围 |
| [ppo_shared.py](ppo_shared.py) | 左右臂各自独立的 `ActorCritic(37 -> 8)` 与 `Adam` 优化器、双臂独立 GAE-λ 缓冲区 `DualRolloutBuffer`，支持 `.pt` 与 `*_actor.npz` 导出 |
| [train.py](train.py) | 训练入口，支持 `--phase reach/grasp/full`、双臂各自达标才晋级的课程学习、断点续训与 `best_*_model.pt` 保存 |
| [eval.py](eval.py) | 单阶段或两阶段滞回串联（`--reach-checkpoint` + `--grasp-checkpoint`）的无头评估与 3D 视口回放 |
| [interactive_demo.py](interactive_demo.py) | 本地 Web 交互式演示台：鼠标点击/拖拽或滑块移动方块位置，点击按钮即可触发 `1A IK + Grasp` 抓取 |
| [test_env.py](test_env.py) | 静态执行器阻尼、三阶段重力落稳、物理稳定性与双臂 PPO 更新单元测试 |
| [studio/sim_plugin.py](studio/sim_plugin.py) | MuJoCo Studio 交互插件：自动成对加载 `*_actor.npz` 并在两阶段间滞回切换 |
| [CODE_MAP.md](CODE_MAP.md) | 模块定位、公开接口、数据流与关键参数索引 |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | 按时间戳记录每次算法演进、定量评估与“验尸”归因日志 |

## 快速使用（`t88` 环境）

```powershell
# 1. 运行环境与 PPO 闭环自检
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.test_env

# 2. 分阶段训练 Reach（移动到预抓取位）与 Grasp&Lift（夹取抬升）
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.train --phase reach --total-steps 400000 --device cpu
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.train --phase grasp --total-steps 400000 --device cpu

# 3. 断点续训（保留阶段、步数与优化器状态）
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.train --resume dual_arm_grasp_rl/checkpoints/best_grasp_model.pt --phase grasp --total-steps 800000 --lr 5e-5 --device cpu

# 4. 两阶段联合评估与 3D 可视化回放（支持 rl / ik / residual 三种 Reach 模式）
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.eval --reach-checkpoint dual_arm_grasp_rl/checkpoints/best_reach_model.pt --grasp-checkpoint dual_arm_grasp_rl/checkpoints/best_grasp_model.pt --stage 0 --episodes 20

# 5. 纯物理有界 IK (1A) 与 IK Base + Residual PPO 训练/评估
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.train --phase reach --residual-reach --residual-scale 0.25 --total-steps 150000 --device cpu
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.eval --reach-mode ik --grasp-checkpoint dual_arm_grasp_rl/checkpoints/best_grasp_model.pt --stage 2 --episodes 20
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.eval --reach-mode residual --reach-checkpoint dual_arm_grasp_rl/checkpoints/residual_reach_model.pt --grasp-checkpoint dual_arm_grasp_rl/checkpoints/best_grasp_model.pt --stage 2 --episodes 20

# 6. 方法 B：纯 IK 真实交接态上的 Grasp 微调与评估
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.train --resume dual_arm_grasp_rl/checkpoints/best_grasp_model.pt --phase grasp --ik-handoff --lr 5e-5 --total-steps 2300000 --device cpu
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.eval --reach-mode ik --grasp-checkpoint dual_arm_grasp_rl/checkpoints/handoff_best_grasp_model.pt --stage 2 --episodes 20

# 7. 启动交互式 Web 演示台（支持拖拽/滑块移动方块并点击开始抓取）
D:\software\Anaconda\envs\t88\python.exe -m dual_arm_grasp_rl.interactive_demo --stage 1
```
