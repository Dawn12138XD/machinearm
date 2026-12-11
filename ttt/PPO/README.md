# 机械臂 PPO 强化学习点位/位姿控制与逆运动学解算工程全案说明书
# (Engineering Specification: PPO-based 7-DOF PTP/Pose Control & IK Solver)

本技术方案针对已构建的 `arm4` 7 自由度机械臂（物理定义 [models/arm4/arm4.xml#L1](models/arm4/arm4.xml#L1) 与装配场景 [models/arm4/scene.xml#L1](models/arm4/scene.xml#L1)），基于**近端策略优化 (Proximal Policy Optimization, PPO)** 深度强化学习算法，设计并实施点到点 (Point-to-Point, PTP) 逆运动学自适应解算与闭环动态伺服控制体系。

本工程严格贯彻**“坚决不重复造轮子，全面复用并通用化增强现有工程资产”**原则，打通高层智能逆解规划与底层刚体物理伺服，已全面启用 **NVIDIA GeForce RTX 3060 Laptop GPU** 进行 CUDA 张量高频加速与增量式断点续训。

---

## 1. 核心理论概念：马尔可夫决策过程 (MDP) 的数学本质与作用

### 1.1 什么是马尔可夫性 (Markov Property)
在概率论与随机控制中，若一个随机过程在时刻 $t+1$ 的状态概率分布**仅取决于当前时刻的状态 $s_t$ 与施加的控制动作 $a_t$**，而与过去历史时刻 $(s_{t-1}, a_{t-1}, \dots, s_0, a_0)$ 完全无关（条件独立），则称该过程具备**无后效性（马尔可夫性）**：
$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots, s_0, a_0) = P(s_{t+1} \mid s_t, a_t)$$

### 1.2 为什么强化学习必须建立马尔可夫决策过程 (MDP)
强化学习算法（PPO、TRPO、SAC 等）的所有基石理论，均严格依赖系统满足连续马尔可夫决策过程五元组 $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$：
1. **贝尔曼递归方程 (Bellman Equation)**：状态价值 $V(s) = \mathbb{E}[r + \gamma V(s')]$ 的递推求解必须假设当前状态 $s$ 能够完全代表系统当前所处情境。若观测丢失关键动态信息（非马尔可夫），贝尔曼方程将产生系统性偏差；
2. **广义优势估计 (GAE-$\lambda$)**：时序差分残差 $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ 要求状态转换具备齐次单步转移性质；
3. **消除历史序列依赖，实现极速实时推断**：满足马尔可夫性后，策略网络 $\pi_\theta(a_t|s_t)$ 无需采用沉重复杂的递归网络（RNN/LSTM）去记忆几百步前的历史动作，只需采用**轻量级前馈多层感知机 (MLP)**，便能在亚毫秒级（$<0.2\,\text{ms}$）直接输出当前最优控制量，满足工业级高频闭环伺服要求。

### 1.3 机械臂控制中，状态向量如何实现“物理完备性”
多刚体动力学系统遵循二阶牛顿-拉格朗日微分方程：
$$M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = \tau$$
- **若状态只包含关节位置 $q$**：当机械臂处于同一空间构型时，它可能正处于静止状态，也可能正以 $2\,\text{rad/s}$ 高速冲向极限限位，或带有巨大反向动量。单凭位置 $q$ 根本无法推断下一步演变，违背马尔可夫性；
- **完备状态构造原则**：状态必须将**广义坐标 $q$（几何构型）**、**广义速度 $\dot{q}$（动量与惯性状态）**、**末端相对目标位移与距离 $\Delta p, d$（任务空间目标差）**以及**上一时刻动作 $a_{t-1}$（执行器记忆与一阶变化率）**整合为一体。一旦此向量确定，机械臂的即时动力学演化与目标逼近方向即被完全确定，严格满足一阶马尔可夫性质。

---

## 2. 逆运动学与关节驱动的解耦架构（方案 B 的本质优势）

在动作空间选型中，系统采用**增量式关节位置残差控制 (Incremental Position Control)**（实现见 [`ttt/PPO/arm_env.py#L196`](arm_env.py#L196)）：
$$a_t \in [-1, 1]^7 \implies q_{\text{cmd}, t} = \text{clip}\left( q_t + \Delta q_{\max} \cdot a_t, \, q_{\min}, \, q_{\max} \right)$$

### 2.1 彻底实现“逆运动学”与“关节驱动”的两层解耦
该方案在控制拓扑上形成了清晰的高低层解耦闭环：
```
  [任务空间目标]  p_target
         │
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 高层智能逆运动学解算器 (High-level IK Intelligence)           │
  │  - 模块：PPO 策略网络 π_θ(a_t | s_t) (运行于 RTX 3060 CUDA)    │
  │  - 职责：观测末端与目标的空间位姿误差，自主避开奇异点与限位，      │
  │          输出关节最优运动增量 Δq = Δq_max · a_t               │
  │  - 数理本质：学习自适应非线性广义逆雅可比映射 J^†_θ(q, Δp)        │
  └──────────────────────────────────────────────────────────────┘
         │
         │ 下发期望构型目标指令: q_cmd = q_t + Δq
         ▼
  ┌──────────────────────────────────────────────────────────────┐
  │ 底层物理动力学与关节驱动器 (Low-level Physics & Actuators)     │
  │  - 模块：MuJoCo 刚体动力学引擎 (复用 DynamicsSimulator)        │
  │  - 执行器：arm4.xml 内置阶梯 PD 控制器 (kp=80~5, kv=8~0.5)     │
  │  - 积分器：implicitfast 500 Hz 隐式快速欧拉积分器              │
  │  - 职责：克服重力、科氏力、惯性与阻尼，将关节实际角度 q 闭环推向 q_cmd │
  └──────────────────────────────────────────────────────────────┘
```
- **拒绝力矩重复造轮子**：直接复用 [`models/arm4/arm4.xml#L59`](models/arm4/arm4.xml#L59) 中已经校准调试成熟的 7 轴 `<position kp="..." kv="..."/>` 执行器，避免在 RL 内部重新学习如何抗重力和克服关节摩擦；
- **即插即用互换性**：高层 PPO 网络解算出的关节构型既可在仿真中执行，亦可无缝对接实体机器人的底层电机驱动板（伺服位置模式输入）。

---

## 3. 姿态控制需求深度剖析与双模式设计 (Position vs. Orientation)

### 3.1 模式 A：【3-DOF 纯位置点位控制 (Position-Only Reach)】
- **应用场景**：点对点触碰、工作空间测距、大范围灵巧转移；
- **特点**：收敛极快，充分释放 4 个零空间自运动维度；
- **状态空间**：$\mathcal{S} \in \mathbb{R}^{31}$，包含 $\bar{q}(7), \dot{\bar{q}}(7), p_{\text{ee}}(3), p_{\text{target}}(3), \Delta p(3), d(1), a_{t-1}(7)$。

### 3.2 模式 B：【6-DOF 全位姿空间控制 (Position + Orientation Reach & Align)】
- **应用场景**：末端工具垂直向下（对准桌面靶点）、沿特定法向量平行对准；
- **姿态误差数学建模**：
  设末端实际姿态四元数为 $q_{\text{ee}} = [w_e, x_e, y_e, z_e]^\top \in \mathbb{S}^3$，目标期望姿态四元数为 $q_{\text{target}} = [w_d, x_d, y_d, z_d]^\top$。
  1. *测地线空间角误差 (Geodesic Angular Distance)*：
     $$\theta_{\text{err}} = 2 \arccos\left( \min\left( 1.0, \, |q_{\text{ee}}^\top q_{\text{target}}| \right) \right) \in [0, \pi]$$
  2. *末端工具特征轴对齐度 (Tool Vector Alignment)*：
     取末端连杆 Z 轴向世界单位矢量 $z_{\text{tool}} = R(q_{\text{ee}}) \begin{bmatrix} 0 & 0 & 1 \end{bmatrix}^\top$ 与期望对准单位矢量 $v_{\text{des}}$：
     $$\phi_{\text{align}} = 1.0 - z_{\text{tool}}^\top v_{\text{des}} \in [0, 2]$$
- **状态空间扩充 ($\mathcal{S} \in \mathbb{R}^{36}$)**：
  $$s_t = \begin{bmatrix} \bar{q}_t & \dot{\bar{q}}_t & p_{\text{ee}, t} & p_{\text{target}, t} & \Delta p_t & d_t & q_{\text{ee}, t} & \theta_{\text{err}, t} & a_{t-1} \end{bmatrix}^\top$$
- **多尺度引力势阱与终端精度阶梯强励体系**（代码实现见 [`ttt/PPO/arm_env.py#L240`](arm_env.py#L240)）：
  $$R(s_t, a_t) = r_{\text{dist}} + r_{\text{term\_well}} + r_{\text{success}} + r_{\text{smooth}} + r_{\text{energy}} + r_{\text{limit}} + r_{\text{ori}}$$
  针对训练易卡在 $40\,\text{mm}$ 平台期的问题，重构了深水区奖励地貌：
  1. *宏观线性牵引与中程高斯势阱*：
     $$r_{\text{dist}} = - 1.5 \cdot d + 3.0 \cdot \exp\left( - \frac{d^2}{2 \sigma_{\text{mid}}^2} \right), \quad \sigma_{\text{mid}} = 0.06\,\text{m}$$
  2. *终端微观高精陡峭吸引阱 (专攻最后一段距离)*：
     $$r_{\text{term\_well}} = 5.0 \cdot \exp\left( - \frac{d^2}{2 \sigma_{\text{fine}}^2} \right), \quad \sigma_{\text{fine}} = 0.020\,\text{m}$$
     在 $15 \sim 40\,\text{mm}$ 区间形成强力的向心负梯度（$\frac{\partial r}{\partial d} \approx -150$），有力打破舒适区；
  3. *多级连续阶梯跃升奖励*：
     $$r_{\text{success}} = \begin{cases} +2.0 & d < 40\,\text{mm} \\ +5.0 & d < 25\,\text{mm} \\ +10.0 & d < 15\,\text{mm} \\ +25.0 & d < 8\,\text{mm} \;\land\; \|\dot{q}\| < 0.2\,\text{rad/s} \end{cases}$$
  4. *姿态对齐项*（若开启 6-DOF 模式）：
     $$r_{\text{ori}} = - 1.5 \cdot \theta_{\text{err}} + 2.0 \cdot \exp\left( - \frac{\theta_{\text{err}}^2}{2 \times (0.2)^2} \right)$$

---

## 4. “坚决不重复造轮子”：现有代码资产复用与通用化增强

系统坚决杜绝重写 MuJoCo 仿真底层或复制粘贴现有控制逻辑，通过**模块分层与依赖注入**全面盘活现有程序：

### 4.1 核心资产复用矩阵
| 已有源文件 | 原有核心功能 | 本次强化学习直接复用项 | 通用化增强改动说明 (优化原程序) |
| :--- | :--- | :--- | :--- |
| [`ttt/dynamics_simulator.py`](../dynamics_simulator.py) | 多刚体物理推进、500Hz 隐式积分、阶梯 PD 伺服、碰撞与外力扰动、小球 3D 控制、状态查询 | **100% 复用**：`self.model`, `self.data`, `q_min/max`, `nu=7`, 阶梯 PD 控制步进、坐标测距与目标小球联动 | **已新增无头通用接口**（[`ttt/dynamics_simulator.py#L389`](../dynamics_simulator.py#L389)）：增加 `step_headless(n_steps)` 与 `reset_headless()`，使同一个类既能带 3D 界面交互，又能脱离视窗以极高速度进行 RL 并行训练。 |
| [`ttt/trajectory_controller.py`](../trajectory_controller.py) | 正运动学计算、关节角度安全范围校验、限位截断、PSO-IK 寻优与五次多项式规划 | **100% 复用**：[`clamp_joints_rad()`](../trajectory_controller.py#L65), [`is_within_limits_deg()`](../trajectory_controller.py#L78), [`forward_kinematics()`](../trajectory_controller.py#L86) | 作为传统优化算法**权威基准 (Benchmark)**，在测试脚本中与 PPO 智能体同台对标求解速度与精度。 |
| [`models/arm4/scene.xml`](../../models/arm4/scene.xml) & [`arm4.xml`](../../models/arm4/arm4.xml) | 0.35m 抬高底座、防穿透接触参数、阶梯刚度驱动器、目标红球 `target_point` | **100% 复用**：MJCF 模型完全共享，不修改、不另存任何冗余 XML 文件 | 保证训练环境与用户运行 `ttt/main.py` 的物理环境绝对同一。 |
| [`ttt/interaction_panel.py`](../interaction_panel.py) | 2D 独立悬浮 Tkinter 操作面板，目标小球步进调节，姿态预设与算法调用 | **未来无缝挂载**：待策略训练完毕，在面板算法预设区增设 `[🤖 PPO 智能逆解]` 按钮 | 点击即可直接调出训练好的 Actor 网络执行实时点位追踪。 |

---

## 5. 系统文件角色清单与调用拓扑树 (File Dependency & Architecture Call Tree)

```text
machinearm/
├── models/arm4/                                  # [核心物理资产·完全复用]
│   ├── scene.xml                                 # 仿真世界入口 (Pedestal底座 + target_point小球)
│   └── arm4.xml                                  # 7-DOF 机械臂MJCF定义 (implicitfast + 阶梯PD执行器)
│
└── ttt/                                          # [控制总成代码目录]
    ├── dynamics_simulator.py                     # [核心仿真执行器·通用化增强]
    │   ├── 原有: 3D视窗渲染、外力拖拽顺应、阶梯PD闭环跟踪
    │   └── 增强: 提供 step_headless() / reset_headless() 无头高频推演接口 (行389)
    │
    ├── trajectory_controller.py                  # [运动学与规划库·完全复用]
    │   └── 提供: 几何限位截断、正运动学(FK)及 PSO-IK 基准对标算法 (行86)
    │
    ├── interaction_panel.py                      # [2D交互面板·后续对接]
    │   └── 计划增设: [🤖 PPO 智能推断] 交互按键
    │
    ├── main.py                                   # [系统总装入口·完全复用]
    │
    └── PPO/                                      # [强化学习子工程专区·已全部落地编写]
        ├── README.md                             # [本技术文档] 算法原理、MDP设计、复用清单与操作指南
        ├── arm_env.py                            # [RL环境封装层] 兼容 Gymnasium 标准接口 (行31)
        ├── ppo_agent.py                          # [神经网络与算法核心] Actor-Critic + GAE-λ (行31)
        ├── train.py                              # [训练主引擎] GPU(RTX 3060)加速 + 双通道看板 + 自动断点续训 (行46)
        ├── test.py                               # [3D交互验证与评估] 实时鼠标拖拽小球动态跟随 (行29)
        ├── export_onnx.py                        # [轻量化导出工具] 导出 actor.onnx (行40)
        ├── train_ppo.bat                         # [Windows 一键训练] GBK编码, 双击启动 GPU 带看板训练
        ├── test_ppo.bat                          # [Windows 一键测试] GBK编码, 双击启动 3D 交互推断
        ├── checkpoints/                          # [权重池] 存放训练权重 (best_model.pt, latest_model.pt, actor.onnx)
        └── logs/                                 # [日志池] 存放 TensorBoard 曲线与训练指标
```

---

## 6. 运行与操作使用指南 (Execution Guide)

### 6.0 核心超参数速查与调参入口 (Hyperparameter Master Table)
根据工程规范，所有关键超参数均可在代码文件开头或启动指令中直接调节：

| 参数变量名 | 默认值 | 推荐微调区间 | 命令行入参 / 代码定位 | 物理意义与调优响应 |
| :--- | :--- | :--- | :--- | :--- |
| **学习率 `lr`** | `3e-4` | `[1e-5, 5e-4]` | `--lr 3e-4`<br>[`ttt/PPO/ppo_agent.py#L32`](ppo_agent.py#L32) | 梯度下降步长。前期宏观粗收敛用 3e-4，微观微调需退火至 5e-5；调过大易在最优点谷底反复横跳 |
| **本次训练总步数 `total_steps`** | `200,000` | `10万 ~ 100万` | `--total_steps 200000`<br>[`ttt/PPO/train.py#L42`](train.py#L42) | 本次运行环境交互的总环境步数 (20万步约 1000 回合) |
| **经验池容量 `buffer_size`** | `2048` | `[1024, 4096]` | `--buffer_size 2048`<br>[`ttt/PPO/train.py#L43`](train.py#L43) | PPO 单轮采样步数，越大样本多样性越好，但更新延迟增加 |
| **梯度迭代轮数 `update_epochs`** | `10` | `[4, 15]` | `--update_epochs 10`<br>[`ttt/PPO/train.py#L45`](train.py#L45) | 单轮经验池数据用于反向传播重复利用的轮数 |
| **批次大小 `batch_size`** | `64` | `[32, 128]` | `--batch_size 64`<br>[`ttt/PPO/train.py#L44`](train.py#L44) | 神经网络梯度回传的 Mini-batch 样本数 |
| **自适应退火 `Adaptive LR`** | `开启` | `默认开启` | `--no_adaptive_lr`<br>[`ttt/PPO/ppo_agent.py#L185`](ppo_agent.py#L185) | 动态检测末端误差平台期（连续 4 轮极差 <2.5mm）或反复横跳（震荡变号），自动衰减 lr (x0.75) |
| **单步关节增量 $\Delta q_{\max}$** | `0.05 rad` | `[0.02, 0.08]` | `--delta_q_max 0.05`<br>[`ttt/PPO/arm_env.py#L24`](arm_env.py#L24) | 单步最大动作幅度。40mm微调期可收窄为 0.02 rad 消除过冲 |

### 6.1 启动 PPO 强化学习训练（默认启用 NVIDIA RTX 3060 GPU 加速）
#### 方式 A：双击运行快捷脚本
双击运行 [`ttt/PPO/train_ppo.bat`](train_ppo.bat) 即可一键拉起训练（默认启用 GPU 与实时折线看板）。

#### 方式 B：终端命令行启动（支持丰富调优参数）
```powershell
# 1. 默认 GPU 加速训练 (弹出 Matplotlib 实时 4 折线动态监控看板，自动继承上次权重)
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/train.py --vis_plot

# 2. 边训练边看 3D 物理窗口 (3D 机械臂实时渲染推演)
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/train.py --render --vis_plot

# 3. 极速纯无头后台训练 (关闭绘图与 3D 窗口，专用于快速产出大量步数)
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/train.py --no_vis --total_steps 500000

# 4. 开启 6-DOF 全位姿控制模式
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/train.py --pose_mode --vis_plot
```

### 6.2 增量断点续训与参数持续累积优化机制 (Continuous Incremental Training)
代码实现：[`ttt/PPO/train.py#L220`](train.py#L220) 与 [`ttt/PPO/ppo_agent.py#L255`](ppo_agent.py#L255)
系统已实现**全状态增量参数记忆与自动续训机制**：
1. **自动历史参数感知**：每次启动 `train.py` 时，系统自动在 `checkpoints/` 中检索并载入 `latest_model.pt`（或 `best_model.pt`），自动继承前次训练成果，**绝不从零重训**；
2. **优化器动量无缝继承 (Adam Momentum & Variance Preservation)**：不仅载入神经网络权重，还将优化器内部的二阶方差矩 $v_t$ 与一阶动量 $m_t$ 完整恢复，防止重新初始化导致的动量突变破坏已有策略稳定性；
3. **元数据无缝续跑**：自动恢复全局累计步数、累计训练回合数、历史最优平均定位误差与课程学习阶段（如已晋级阶段 2 则绝不退化至阶段 1）；
4. **灵活操控指令**：
   - **默认无缝续训**：直接运行 `train_ppo.bat` 或 `python ttt/PPO/train.py`（在已有参数上持续优化）；
   - **强制从零开始**：`python ttt/PPO/train.py --from_scratch`（抹去历史从头训练）；
   - **指定快照断点**：`python ttt/PPO/train.py --load_path checkpoints/model_step_50000.pt`。

### 6.3 启动 3D 交互式推断验证（鼠标拖拽目标小球实时跟随）
#### 从统一菜单或快捷脚本启动

双击 [../start.bat:35](../start.bat#L35)，选 **2 PPO 策略回放**，再选与本地权重匹配的 arm4 原版、最终版或最终带夹爪版。选择 `N` 直接启动 MuJoCo，选择 `Y` 后输入 STM32 控制板的 COM 口。只读检测先发 `0x30` 查询七轴状态，再发 Ping。终端显示实际角度、状态等反馈，收到有效 `0x81` 后释放串口并进入回放。串口打开或状态查询失败时停在终端，`Q` 可退出。策略回放的动作由 MuJoCo 执行。[../start.bat:55](../start.bat#L55) · [../dm_motor_serial/__main__.py:16](../dm_motor_serial/__main__.py#L16) · [控制板串口说明](../../README.md#控制板串口与只读检查)

也可双击 `test_ppo.bat`，直接加载 arm4 原版的本地权重并打开 3D 交互视窗。[test_ppo.bat:1](test_ppo.bat#L1) · [test.py:318](test.py#L318)

#### 从终端启动
```powershell
# 启动 3D 视窗，双击红球按住 Ctrl+右键任意拖动，机械臂实时跟随
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/test.py

# 运行 50 轮全域基准压力测试 (统计毫米级误差与达标率)
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/test.py --benchmark --trials 50
```

### 6.4 导出为生产级标准 ONNX 格式
```powershell
& "D:\software\Anaconda\envs\t88\python.exe" ttt/PPO/export_onnx.py
```
- 模型将自动保存至 [`ttt/PPO/checkpoints/actor.onnx`](checkpoints/actor.onnx)，并自动执行 ONNX Runtime 数值对齐校验（误差 $< 10^{-8}$）。

---

## 7. 关键调参指南与物理响应规律

| 算法/环境超参数 | 推荐基准值 | 调节区间 | 物理与收敛响应规律 |
| :--- | :--- | :--- | :--- |
| **单步最大关节增量 $\Delta q_{\max}$** | `0.05 rad` ($\approx 2.86^\circ$) | `[0.02, 0.10]` | **调大**：机械臂运动速度上限提高，但易引发末端超调震荡甚至位置控制器过冲；<br>**调小**：运动更细腻平稳，但在大位移任务中易超时。 |
| **决策子步数 $n_{\text{substeps}}$** | `10` ($50\,\text{Hz}$) | `[5, 25]` | **调大**：决策频宽下降（更接近宏观轨迹规划），动作更迟缓；<br>**调小**：决策频宽上升，反应灵敏，但对策略网络高频抗噪能力要求陡增。 |
| **高斯核距离权重 $w_{\text{exp}}$** | `3.0` | `[1.0, 8.0]` | **调大**：靠近目标点时的吸引梯度极陡峭，促进毫米级稳态误差快速收敛；<br>**过大**：导致局部梯度过大掩盖平滑惩罚，产生高频微小抖动。 |
| **姿态角误差权重 $w_{\text{ori}}$** | `1.5` | `[0.5, 4.0]` | **调大**：强烈优先对齐末端朝向，但可能在姿态与位置冲突时延缓点位到达；<br>**调小**：优先冲向点位，姿态调整相对松散。 |
| **平滑惩罚系数 $w_{\text{acc}}$** | `0.2` | `[0.05, 0.8]` | **调大**：强力压制关节相邻周期的动作突变，轨迹如丝般顺滑；<br>**过大**：机械臂表现出过大虚拟黏滞阻尼，响应迟钝不愿运动。 |
| **PPO 裁剪范围 $\epsilon$** | `0.2` | `[0.1, 0.3]` | **调大**：允许单次梯度更新迈出更大步长，前期收敛快但易崩溃；<br>**调小**：策略更新保守平稳，防止破坏已有探索成果。 |
| **学习率 $\alpha$ (Learning Rate)** | `3e-4` (带线性衰减) | `[1e-4, 5e-4]` | **调大**：加速初始阶段粗收敛；后期易在最优点附近振荡震颤；<br>**推荐**：搭配 Linear Annealing 在训练过程中线性递减至 `1e-5`。 |
| **近场主动制动阻尼权重 $w_{\text{brake}}$** | `0.25` (触发半径 8cm) | `[0.15, 0.40]` | **调大**：强迫机械臂在接近目标 8cm 内急刹减速，彻底根除 Flyby / Overshoot 冲出；<br>**调小**：制动减弱，极易由于动量过大高速掠过甩飞。 |
| **微观深水势阱半径 $\sigma_{\text{fine}}$** | `0.035 m` (35mm) | `[0.03, 0.045]` | **调大**：彻底填补 40~80mm 的奖励平原，平滑向心负梯度引导末端向内收敛；<br>**调小**：过小（如 20mm）会导致势阱极其陡峭狭窄，外部缺乏梯度。 |
| **达标悬停步数门槛 $N_{\text{streak}}$** | `8 步` (0.16s 稳态) | `[5, 12]` | **调小**：避免长悬停期内微小抖动破坏达标，使策略更早触发早停大额成就奖励 (+30)；<br>**调大**：要求更长时间的绝对静止，初期收敛极为艰难。 |
| **软限位屏障激活阈值 $q_{\text{lim}}$** | `0.92` (惩罚系数 0.8) | `[0.90, 0.95]` | **调大**：释放 Stage 2 柱面极限工作空间下的大臂前伸自由度，避免边缘过早畏缩；<br>**调小**：更保守的行程限制，但大跨度姿态容易因被过度扣分而不敢伸展。 |
