# MuJoCo 7-DOF 机械臂 SAC 连续动作深度强化学习系统 (Soft Actor-Critic)

本项目为完全独立于 PPO 的离线策略最大熵连续强化学习（Maximum Entropy Deep Reinforcement Learning）控制系统。基于 **Haarnoja et al. (ICML 2018)** 经典论文《*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*》与伯克利机器人连续控制规范（参考 `rail-berkeley/softlearning` 与 `pranz24/pytorch-soft-actor-critic`）进行自主移植适配。

系统面向 **7 自由度机械臂** 的空间毫米级灵巧点位到达与逆运动学解算，集成了 **对角高斯策略重参数化采样 (Reparameterization Trick)**、**双剪裁评判网络 (Twin-Q Critic)**、**自适应熵温度调节器 (Automatic Alpha Tuning)**、**无限制步数持续训练引擎**，并针对 **NVIDIA GeForce RTX 3060** 进行了全链路 CUDA 显存与张量计算加速。

---

## 目录导航
1. [系统架构与模块拓扑](#1-系统架构与模块拓扑)
2. [快速开始与一键运行脚本](#2-快速开始与一键运行脚本)
3. [核心数理机制与算法深度推导](#3-核心数理机制与算法深度推导)
   - 3.1 [最大熵强化学习目标函数 (Maximum Entropy Objective)](#31-最大熵强化学习目标函数-maximum-entropy-objective)
   - 3.2 [重参数化高斯策略与 Tanh 雅可比行列式修正](#32-重参数化高斯策略与-tanh-雅可比行列式修正)
   - 3.3 [双剪裁 Q 网络与目标贝尔曼方程 (Clipped Double-Q Critic)](#33-双剪裁-q-网络与目标贝尔曼方程-clipped-double-q-critic)
   - 3.4 [自适应熵温度 α 对偶梯度下降调优 (Automatic Entropy Tuning)](#34-自适应熵温度-α-对偶梯度下降调优-automatic-entropy-tuning)
   - 3.5 [Polyak 目标网络软更新机制 (Soft Target Update)](#35-polyak-目标网络软更新机制-soft-target-update)
   - 3.6 [多尺度连续引力势阱复合奖励函数体系](#36-多尺度连续引力势阱复合奖励函数体系)
4. [超参数全局速查表与工程调优指南](#4-超参数全局速查表与工程调优指南)
5. [模型格式转换与工业落地部署 (ONNX Export)](#5-模型格式转换与工业落地部署-onnx-export)

---

## 1. 系统架构与模块拓扑

本工程严格践行模块化高内聚解耦规范，完全独立于 `ttt/PPO` 目录：

```text
ttt/SAC/
├── arm_env.py             # 独立封装的 Gymnasium 7-DOF 机械臂交互环境与多尺度势阱奖励
├── sac_agent.py           # SAC 核心算法：GaussianPolicy、TwinQNetwork、ReplayBuffer、自动熵调控
├── train.py               # 无限制步数持续训练引擎 (RTX 3060 CUDA 加速 + 实时动态 Matplotlib 双轴看板)
├── test.py                # 3D 物理视窗交互推断与动态轨迹跟随 (Ctrl+右键拖拽目标小球)
├── export_onnx.py         # 策略网络轻量化 ONNX 格式导出与数值一致性校验工具
├── train_sac.bat          # Windows 一键启动训练脚本 (GBK ANSI 编码)
├── test_sac.bat           # Windows 一键交互评估脚本 (GBK ANSI 编码)
└── README.md              # 核心数理原理与工程手册 (本文档)
```

---

## 2. 快速开始与一键运行脚本

环境依赖统一锁定在 **Anaconda `t88`**（Python 解释器：`D:\software\Anaconda\envs\t88\python.exe`）。

### 方式一：双击或在终端运行批处理脚本
- **启动持续训练 (无限步数，RTX 3060 加速 + 实时监控)**：
  ```bat
  train_sac.bat
  ```
- **启动 3D 交互推断 (鼠标拖动红球，机械臂实时跟随)**：
  ```bat
  test_sac.bat
  ```

### 方式二：PowerShell 命令行精细化传参启动
- **开启训练（默认开启实时折线图看板）**：
  ```powershell
  & "D:\software\Anaconda\envs\t88\python.exe" ttt/SAC/train.py --vis_plot --total_steps 0
  ```
- **开启训练并同时弹出 3D 物理视窗**：
  ```powershell
  & "D:\software\Anaconda\envs\t88\python.exe" ttt/SAC/train.py --render --vis_plot
  ```
- **执行自动化 50 回合基准压力测试**：
  ```powershell
  & "D:\software\Anaconda\envs\t88\python.exe" ttt/SAC/test.py --benchmark --episodes 50
  ```

---

## 3. 核心数理机制与算法深度推导

### 3.1 最大熵强化学习目标函数 (Maximum Entropy Objective)
代码实现：[`ttt/SAC/sac_agent.py#L116`](ttt/SAC/sac_agent.py#L116)

传统强化学习旨在最大化期望累积折扣回报 $\sum_t \mathbb{E}[r(s_t, a_t)]$。SAC 引入信息论中的 **香农微分熵 (Differential Shannon Entropy)** $\mathcal{H}(\pi(\cdot|s_t)) = \mathbb{E}_{a \sim \pi}[-\log \pi(a|s_t)]$ 作为探索正则化项，构建最大熵强化学习目标：

$$J(\pi) = \sum_{t=0}^{\infty} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi} \left[ \gamma^t \Big( r(s_t, a_t) + \alpha \mathcal{H}(\pi(\cdot | s_t)) \Big) \right]$$

- $\alpha > 0$ 为**温度系数 (Temperature Parameter)**，决定了策略在“最大化物理奖励”与“最大化探索不确定性”之间的权衡；
- **物理机理优势**：在机械臂多关节冗余空间中，存在多组关节构型均可触达同一空间点位（逆解多解性）。最大熵正则化促使策略保留所有等价值的可行路径，显著提升在遇到关节软限位或外界力学干扰时的鲁棒性与脱困能力。

### 3.2 重参数化高斯策略与 Tanh 雅可比行列式修正
代码实现：[`ttt/SAC/sac_agent.py#L77`](ttt/SAC/sac_agent.py#L77)

#### 1. 高斯对角协方差重参数化采样 (Reparameterization Trick)
为了让梯度能够从 Critic 价值网络无损反向传播回 Actor 策略网络，策略网络输出无界隐变量分布的期望均值 $\mu_\theta(s)$ 与对数方差 $\log \sigma_\theta(s)$：

$$u \sim \mathcal{N}\big(\mu_\theta(s), \, \text{diag}(\sigma_\theta^2(s))\big) \iff u = \mu_\theta(s) + \sigma_\theta(s) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

#### 2. 连续动作有界映射与雅可比修正
机械臂关节增量控制指令受物理限幅约束 $a \in [-1, 1]^D$，采用双曲正切函数实现平滑非线性有界挤压：

$$a = \tanh(u)$$

根据多维随机变量变换的概率密度微分法则，动作 $a$ 的对数概率密度等于隐空间高斯密度减去变换雅可比矩阵的对数行列式绝对值：

$$\pi_\theta(a|s) = \mu_\theta(u|s) \cdot \left| \det \left( \frac{\partial a}{\partial u} \right) \right|^{-1}$$

由于 $a_i = \tanh(u_i)$ 的偏导为对角矩阵，其导数为 $\frac{da_i}{du_i} = 1 - \tanh^2(u_i)$，因此修正公式为：

$$\log \pi_\theta(a|s) = \sum_{i=1}^D \log \mathcal{N}\left( u_i; \mu_i(s), \sigma_i^2(s) \right) - \sum_{i=1}^D \log \left( 1 - \tanh^2(u_i) + \epsilon_{\text{num}} \right)$$

在代码中通过引入 $\epsilon_{\text{num}} = 10^{-6}$，彻底避免了 $u_i \to \pm \infty$ 时除零或 $\log(0)$ 导致的数值崩溃。

### 3.3 双剪裁 Q 网络与目标贝尔曼方程 (Clipped Double-Q Critic)
代码实现：[`ttt/SAC/sac_agent.py#L116`](ttt/SAC/sac_agent.py#L116)

为消除标准 Q-Learning 在函数逼近下累积的严重过估计偏置（Overestimation Bias），SAC 并行维护两个独立的评判网络 $Q_{\phi_1}(s, a)$ 与 $Q_{\phi_2}(s, a)$ 及其延迟目标网络 $Q_{\bar{\phi}_1}, Q_{\bar{\phi}_2}$。

#### 1. 贝尔曼目标值解算
从经验回放池 $\mathcal{D}$ 采样四元组 $(s, a, r, s', d)$，下一状态动作从当前策略网络重新采样 $\tilde{a}' \sim \pi_\theta(\cdot | s')$，目标值取两组评判网络的下界：

$$y = r + \gamma (1 - d) \left( \min_{j=1,2} Q_{\bar{\phi}_j}(s', \tilde{a}') - \alpha \log \pi_\theta(\tilde{a}' | s') \right)$$

#### 2. Critic 损失函数
通过均方误差 (MSE) 优化两个 Q 网络的参数：

$$\mathcal{L}_Q(\phi_1, \phi_2) = \frac{1}{2} \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \big( Q_{\phi_1}(s, a) - y \big)^2 + \big( Q_{\phi_2}(s, a) - y \big)^2 \right]$$

### 3.4 自适应熵温度 α 对偶梯度下降调优 (Automatic Entropy Tuning)
代码实现：[`ttt/SAC/sac_agent.py#L155`](ttt/SAC/sac_agent.py#L155)

固定超参数 $\alpha$ 难以适应不同训练阶段（前期需大探索，后期需精细微调）。SAC 将策略熵作为约束优化问题，通过拉格朗日乘子法自动调节 $\alpha$：

$$\min_\pi \mathbb{E}\left[ \sum_t - r(s_t, a_t) \right] \quad \text{s.t.} \quad \mathbb{E}\left[ -\log \pi(a_t|s_t) \right] \ge \bar{\mathcal{H}}$$

其中目标策略熵基准值设定为负动作维度 $\bar{\mathcal{H}} = - \dim(\mathcal{A}) = -7.0$。对应的 $\alpha$ 优化目标损失为：

$$\mathcal{L}(\alpha) = \mathbb{E}_{a_t \sim \pi_\theta} \left[ -\alpha \cdot \Big( \log \pi_\theta(a_t|s_t) + \bar{\mathcal{H}} \Big) \right]$$

在工程实现中，对数温度 $\log \alpha$ 设为可训练标量，梯度反向传播时将策略动作的概率密度截断：

$$\nabla_{\log \alpha} \mathcal{L}(\alpha) = - \mathbb{E} \left[ \Big( \log \pi_\theta(a_t|s_t) + \bar{\mathcal{H}} \Big) \right]$$
- 当当前策略熵偏低（即 $-\log \pi < \bar{\mathcal{H}}$，探索不足）时，梯度为正，推动 $\alpha$ 增大，强制策略扩展探索面；
- 当当前策略熵偏高（随机性过强，难以精确定位）时，梯度为负，拉低 $\alpha$，使策略聚焦于最大化物理控制回报。

### 3.5 Polyak 目标网络软更新机制 (Soft Target Update)
代码实现：[`ttt/SAC/sac_agent.py#L155`](ttt/SAC/sac_agent.py#L155)

与 DQN 定期硬拷贝不同，SAC 采用指数移动平均 (Polyak Averaging) 对评判目标网络进行平滑更新，更新步长 $\tau = 0.005$：

$$\bar{\phi}_j \leftarrow (1 - \tau) \bar{\phi}_j + \tau \phi_j, \quad j \in \{1, 2\}$$

确保时序差分目标 $y$ 具有极高的连续平滑性，根除 Critic 在训练高频迭代下的数值震颤。

### 3.6 多尺度连续引力势阱复合奖励函数体系
代码实现：[`ttt/SAC/arm_env.py#L251`](ttt/SAC/arm_env.py#L251)

针对机械臂从远场米级空间向近场毫米级工件点位过渡的动力学特征，构建无死区的复合奖励梯度面：

$$R_{\text{total}} = r_{\text{dist}} + r_{\text{terminal\_well}} + r_{\text{brake}} + r_{\text{success}} + r_{\text{smooth}} + r_{\text{energy}} + r_{\text{limit}} + r_{\text{terminal\_bonus}}$$

1. **宏观线性拉拽与中程引力核**：
   $$r_{\text{dist}} = -1.5 \, d + 3.0 \exp\left( -\frac{d^2}{2 \sigma_{\text{mid}}^2} \right), \quad \sigma_{\text{mid}} = 0.08\,\text{m}$$
2. **终端高精微观吸引势阱**：
   $$r_{\text{terminal\_well}} = 6.0 \exp\left( -\frac{d^2}{2 \sigma_{\text{fine}}^2} \right), \quad \sigma_{\text{fine}} = 0.035\,\text{m}$$
3. **近场主动动力学制动惩罚**：
   $$r_{\text{brake}} = \begin{cases} -0.25 \left( 1 - \frac{d}{0.08} \right) \sum_{i=1}^7 \left(\frac{\dot{q}_i}{\dot{q}_{\max}}\right)^2, & d < 0.08\,\text{m} \\ 0, & \text{otherwise} \end{cases}$$
4. **阶梯高精达标强励与稳定悬停成就奖**：
   - 当 $d < 40\,\text{mm}$：$+2.0$；$d < 25\,\text{mm}$：$+3.0$；$d < 15\,\text{mm}$：$+5.0$；$d < 10\,\text{mm}$：$+10.0$；
   - 当末端连续处于 $15\,\text{mm}$ 公差带且关节角速度 $\|\dot{q}\| < 0.5\,\text{rad/s}$ 累计达 8 步（0.16s 稳态），触发早停并奖励 $r_{\text{terminal\_bonus}} = +30.0$。

---

## 4. 超参数全局速查表与工程调优指南

| 参数变量名          | 默认值        | 推荐微调区间         | 所在代码位置                                                   | 调大物理响应                   | 调小物理响应               |
| :------------- | :--------- | :------------- | :------------------------------------------------------- | :----------------------- | :------------------- |
| `actor_lr`     | `3e-4`     | `1e-4 ~ 5e-4`  | [`ttt/SAC/sac_agent.py#L118`](ttt/SAC/sac_agent.py#L118) | 策略更新激烈，可能在最优解附近震荡        | 策略收敛缓慢，易受局部极小值束缚     |
| `critic_lr`    | `3e-4`     | `1e-4 ~ 1e-3`  | [`ttt/SAC/sac_agent.py#L118`](ttt/SAC/sac_agent.py#L118) | 价值估计响应快，但容易引起目标值飘忽       | 价值估计滞后，拖慢策略收敛进度      |
| `buffer_size`  | `200,000`  | `100k ~ 1000k` | [`ttt/SAC/sac_agent.py#L21`](ttt/SAC/sac_agent.py#L21)   | 显存占用提升，样本多样性高，泛化更优       | 显存压力小，但易产生近因过拟合偏差    |
| `batch_size`   | `256`      | `128 ~ 512`    | [`ttt/SAC/train.py#L152`](ttt/SAC/train.py#L152)         | 梯度估计方差降低，RTX 3060 并行吞吐更高 | 计算耗时降低，但单步反向传播梯度噪声增大 |
| `tau` ($\tau$) | `0.005`    | `0.001 ~ 0.02` | [`ttt/SAC/sac_agent.py#L118`](ttt/SAC/sac_agent.py#L118) | 目标网络追踪快，但容易引起贝尔曼不稳定      | 目标网络极稳定，但训练初期收敛滞后    |
| `init_alpha`   | `0.20`     | `0.05 ~ 0.50`  | [`ttt/SAC/sac_agent.py#L118`](ttt/SAC/sac_agent.py#L118) | 初期动作高斯分布方差大，探索能力极强       | 初期偏向贪心利用，易陷入奇异构型死区   |
| `delta_q_max`  | `0.05 rad` | `0.03 ~ 0.08`  | [`ttt/SAC/arm_env.py#L58`](ttt/SAC/arm_env.py#L58)       | 机械臂瞬态动作响应更快，但易引起高频超调     | 轨迹极其平顺，但远距离到达需要更多步数  |

---

## 5. 模型格式转换与工业落地部署 (ONNX Export)

训练产出的最优策略网络可一键导出为标准的 ONNX 格式：

```powershell
& "D:\software\Anaconda\envs\t88\python.exe" ttt/SAC/export_onnx.py
```
- **核心逻辑**：参见 [`ttt/SAC/export_onnx.py#L36`](ttt/SAC/export_onnx.py#L36)，提取 Actor 网络的确定性推断均值分支，并施加动作空间有界缩放；
- **校验保证**：内置 ONNX Runtime 静态图校验与数值对齐测试，确保推断数值与 PyTorch 原生网络最大绝对误差 $< 10^{-5}$，支持免除 Python/PyTorch 依赖直接集成入嵌入式 Linux / C++ 机器人控制器中运行。
