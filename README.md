# MuJoCo 7-DOF 机械臂控制与交互仿真系统

本项目为基于 **MuJoCo 3.4.0** 物理仿真引擎与 **Python (Anaconda t88)** 环境开发的 7 自由度工业/协作机械臂高级动力学仿真与智能控制系统。系统采用模块化高内聚解耦架构，集成了高精度多刚体动力学建模、隐式快速欧拉积分器、粒子群全局逆运动学 (PSO-IK) 寻优、关节限位与速度全约束、五次多项式 $C^2$ 连续平滑轨迹规划、阶梯 PD 闭环伺服自动执行引擎、主动柔顺与阻抗控制体系、空间目标小球 3D 全自由度控制，以及 2D 独立悬浮交互控制面板。

---

## 目录导航
1. [系统运行与启动方式](#1-系统运行与启动方式)
2. [仿真环境配置与世界装配](#2-仿真环境配置与世界装配)
3. [空间目标参考小球 (Target Point) 与实时测距及 3D 操控](#3-空间目标参考小球-target-point-与实时测距及-3d-操控)
4. [机器人动力学、运动学与控制算法（核心专章）](#4-机器人动力学运动学与控制算法核心专章)
   - 4.1 [物理求解器与时间步长数值稳定性 (Implicitfast)](#41-物理求解器与时间步长数值稳定性-implicitfast)
   - 4.2 [机械臂 7-DOF 运动学与关节参数配置](#42-机械臂-7-dof-运动学与关节参数配置)
   - 4.3 [刚体动力学建模与阶梯 PD 闭环控制律（含指令自动执行机制）](#43-刚体动力学建模与阶梯-pd-闭环控制律含指令自动执行机制)
   - 4.4 [粒子群全局寻优逆运动学 (PSO-IK) 与限位全约束机制](#44-粒子群全局寻优逆运动学-pso-ik-与限位全约束机制)
   - 4.5 [五次多项式平滑轨迹规划 (Quintic Trajectory)](#45-五次多项式平滑轨迹规划-quintic-trajectory)
   - 4.6 [机器人柔顺控制与阻抗控制算法体系 (Compliance & Impedance Control)](#46-机器人柔顺控制与阻抗控制算法体系-compliance--impedance-control)
   - 4.7 [强化学习点位控制与逆运动学解算架构 (PPO 智能体与马尔可夫决策过程 MDP)](#47-强化学习点位控制与逆运动学解算架构-ppo-智能体与马尔可夫决策过程-mdp)
   - 4.8 [最大熵离线强化学习连续控制架构：SAC 智能体 (Soft Actor-Critic)](#48-最大熵离线强化学习连续控制架构sac-智能体-soft-actor-critic)
5. [交互控制面板与 3D 视窗操作](#5-交互控制面板与-3d-视窗操作)
6. [系统模块解耦设计与项目目录结构](#6-系统模块解耦设计与项目目录结构)
7. [模型轻量化与转换工具链 (converter)](#7-模型轻量化与转换工具链-converter)
8. [常见问题与调试指南 (FAQ)](#8-常见问题与调试指南-faq)

---

## 1. 系统运行与启动方式

项目统一基于 **Anaconda `t88`** Python 环境（解释器路径：`D:\software\Anaconda\envs\t88\python.exe`）运行，支持在 PowerShell 或终端中直接执行：

### 方式一：启动控制与仿真总成（3D 物理视窗 + 2D 悬浮控制面板）
```powershell
& "D:\software\Anaconda\envs\t88\python.exe" ttt/main.py
```
或进入 `ttt` 目录在已激活 `conda activate t88` 的环境下运行：
```powershell
cd ttt
python main.py
```
- **核心逻辑**：入口程序 [`ttt/main.py#L31`](ttt/main.py#L31) 实例化动力学仿真器与轨迹控制器，后台以 500 Hz 推进物理动力学并在主线程拉起 2D 独立交互面板。

### 方式二：启动独立交互控制面板
```powershell
& "D:\software\Anaconda\envs\t88\python.exe" ttt/interaction_panel.py
```
- **核心逻辑**：调用 [`ttt/interaction_panel.py#L543`](ttt/interaction_panel.py#L543)，独立启动 2D 悬浮控制面板并自动完成仿真器依赖注入。

---

## 2. 仿真环境配置与世界装配

仿真环境的物理世界、光照地表与机械臂装配由以下文件协同定义：

### 2.1 仿真场景总装配文件：[`models/arm4/scene.xml#L1`](models/arm4/scene.xml#L1)
该文件是整个仿真世界的入口，组合了机械臂本体、地表面网格、天空盒、定向光源以及空间固定目标点：
- **基座抬高设计**：配置高度为 0.35m 的支撑圆柱体 [`models/arm4/scene.xml#L14`](models/arm4/scene.xml#L14)（`<geom name="pedestal" type="cylinder" size="0.09 0.1750" pos="0 0 0.1750"/>`），消除机械臂折叠时末端陷入地表的物理穿透隐患；
- **定向全局光照**：在天顶上方架设平行动力学投光 [`models/arm4/scene.xml#L11`](models/arm4/scene.xml#L11)，强化连杆高光与阴影轮廓；
- **渐变天空盒与棋盘格地面**：增强景深对比度，便于直观观察机械臂三维空间位姿。

### 2.2 机械臂本体与动力学配置：[`models/arm4/arm4.xml#L1`](models/arm4/arm4.xml#L1)
- 包含机械臂 7 个活动关节的树状运动链拓扑结构；
- 包含基座及各连杆的质量、质心偏移坐标及对角惯性矩阵；
- 包含 7 组独立的位置伺服驱动器（`<actuator>`）及力矩限幅配置。

---

## 3. 空间目标参考小球 (Target Point) 与实时测距及 3D 操控

为了提供三维作业目标与闭环控制基准，场景中引入了可实时操控的空间参考靶点：

### 3.1 空间无干涉靶点设计：[`models/arm4/scene.xml#L18`](models/arm4/scene.xml#L18)
```xml
<body name="target_point" pos="0.35 0.0 0.55">
  <geom name="target_sphere" type="sphere" size="0.025" rgba="1.0 0.15 0.15 0.8" contype="0" conaffinity="0"/>
  <site name="target_center" type="sphere" size="0.006" rgba="1.0 1.0 1.0 0.95"/>
</body>
```
- **初始世界坐标**：放置在机械臂前方 $[X: +0.35\,\text{m}, \; Y: 0.00\,\text{m}, \; Z: +0.55\,\text{m}]$ 的最优灵巧工作空间内；
- **无动力学干涉配置**：设置 `contype="0" conaffinity="0"`，目标球仅作为空间视觉基准点存在，机械臂末端可穿透触达而不引起反弹力矩或碰撞干涉。

### 3.2 目标小球三维坐标动态控制与实时测距
动力学引擎通过 [`ttt/dynamics_simulator.py#L198`](ttt/dynamics_simulator.py#L198) 与 [`ttt/dynamics_simulator.py#L216`](ttt/dynamics_simulator.py#L216) 提供了目标小球的世界坐标动态更新接口：
- **面板微调与一键复位**：支持通过 2D 面板直接点击 `[-5cm] [-1cm] [+1cm] [+5cm]` 动态改变目标球在三维空间中的 X/Y/Z 坐标，亦支持一键复位至标准初始位置或在灵巧工作空间内随机重置；
- **毫秒级末端距离动态解算**：动力学引擎在后台以 500 Hz 频率实时解算末端到当前小球坐标的欧式空间几何测距 [`ttt/dynamics_simulator.py#L370`](ttt/dynamics_simulator.py#L370)：
$$\Delta d = \| x_{\text{EE}} - x_{\text{target}} \|_2 = \sqrt{(x_7 - x_{\text{target}})^2 + (y_7 - y_{\text{target}})^2 + (z_7 - z_{\text{target}})^2}$$
- 当 $\Delta d < 3.0\,\text{cm}$ 时，控制面板状态标签自动切换为亮绿高亮提示：`距目标: 0.1 cm (已抵达)`。

---

## 4. 机器人动力学、运动学与控制算法（核心专章）

本专章集中阐明工程底层的物理仿真引擎求解机制、机械臂 7-DOF 运动学链拓扑、拉格朗日多刚体动力学方程、阶梯刚度 PD 闭环控制律、粒子群全局逆解寻优（PSO-IK）与限位约束、五次多项式平滑轨迹规划，以及**主动柔顺与阻抗控制核心数理体系**。

### 4.1 物理求解器与时间步长数值稳定性 (Implicitfast)
代码位置：[`models/arm4/arm4.xml#L54`](models/arm4/arm4.xml#L54)
```xml
<option timestep="0.002" integrator="implicitfast"/>
<default>
  <joint damping="0.5" armature="0.05" frictionloss="0.1"/>
  <geom solref="0.01 1.0" solimp="0.9 0.95 0.001"/>
</default>
```

#### 1. 隐式快速欧拉积分 (Implicitfast Integrator) 数理机理
机械臂系统属于高刚度、多自由度强耦合非线性系统。显式积分方法受限于 Courant-Friedrichs-Lewy (CFL) 条件，当关节安装有较大等效位置刚度 $K_p$ 与阻尼 $K_v$ 时，极易产生高频数值发散（爆炸）。
MuJoCo 采用 `implicitfast` 积分器，其离散时间动量平衡方程为：
$$M(q) \frac{\Delta v}{h} = \tau_{\text{act}}(q, v + \Delta v) + J_c^\top f_c - C(q, v) - g(q)$$
其中 $h = \Delta t = 0.002\,\text{s}$ (500 Hz)。将执行器反馈力矩在速度维度作一阶泰勒展开：
$$\tau_{\text{act}}(q, v + \Delta v) \approx \tau_{\text{act}}(q, v) + \frac{\partial \tau_{\text{act}}}{\partial v} \Delta v$$
将速度阻尼雅可比矩阵 $\frac{\partial \tau_{\text{act}}}{\partial v} = -\text{diag}(K_v) \le 0$ 移至方程左侧，得到修正后的广义惯量代数方程：
$$\left[ M(q) - h \frac{\partial \tau_{\text{act}}}{\partial v} \right] \Delta v = h \left[ \tau_{\text{act}}(q, v) + J_c^\top f_c - C(q, v) - g(q) \right]$$
**稳定性本质**：由于 $M(q)$ 为对称正定阵，而 $-h \frac{\partial \tau_{\text{act}}}{\partial v}$ 为非负对角阵，系统系数矩阵恒为**严格正定对称阵**，其特征值实部严格远离虚轴，保证了在 $h = 0.002\,\text{s}$ 步长下的无条件数值稳定性。

#### 2. 接触软约束正则化参数 (solref / solimp)
- **`solref="0.01 1.0"`**：定义弹性接触时间常数 $t_c = 0.01\,\text{s}$ 与阻尼比 $\zeta = 1.0$（临界阻尼）。碰撞接触时法向力以临界阻尼响应迅速耗散动能，彻底消除了连杆碰地时的抖颤与高频弹跳；
- **`solimp="0.9 0.95 0.001"`**：定义接触阻抗约束，使法向约束力的穿透过渡极其平滑。

---

### 4.2 机械臂 7-DOF 运动学与关节参数配置
代码位置：[`models/arm4/arm4.xml#L6`](models/arm4/arm4.xml#L6) 与 [`ttt/trajectory_controller.py#L35`](ttt/trajectory_controller.py#L35)

| 关节编号 | 对应连杆 | 运动形式 / 作用 | 旋转轴向 | 限位范围 (弧度) | 限位范围 (角度) | PD 刚度 (kp / kv) | 视觉配色 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Joint 1** | `joint1` | 基座偏航 (Yaw) | `(0, 0, 1)` | `[-3.1416, 3.1416]` | `[-180.0°, +180.0°]` | `80.0 / 8.0`  | 工业蓝 `#2673D9` |
| **Joint 2** | `joint2` | 大臂俯仰 (Pitch) | `(0, 0, 1)` | `[-1.9199, 1.9199]` | `[-110.0°, +110.0°]` | `80.0 / 8.0`  | 亮银白 `#EBEBEB` |
| **Joint 3** | `joint3` | 大臂横滚 (Roll) | `(0, 0, 1)` | `[-3.1416, 3.1416]` | `[-180.0°, +180.0°]` | `50.0 / 5.0`  | 工业蓝 `#2673D9` |
| **Joint 4** | `joint4` | 肘部俯仰 (Pitch) | `(0, 0, -1)`| `[-1.7453, 1.7453]` | `[-100.0°, +100.0°]` | `30.0 / 3.0`  | 亮银白 `#EBEBEB` |
| **Joint 5** | `joint5` | 小臂横滚 (Roll) | `(0, 0, -1)`| `[-3.1416, 3.1416]` | `[-180.0°, +180.0°]` | `15.0 / 2.0`  | 工业蓝 `#2673D9` |
| **Joint 6** | `joint6` | 腕部俯仰 (Pitch) | `(0, 0, -1)`| `[-1.4661, 1.4661]` | `[-84.0°, +84.0°]`   | `10.0 / 1.0`  | 亮银白 `#EBEBEB` |
| **Joint 7** | `joint7` | 末端旋转 (Roll) | `(0, 0, -1)`| `[-3.1416, 3.1416]` | `[-180.0°, +180.0°]` | `5.0 / 0.5`   | 工业蓝 `#2673D9` |

#### 运动学映射与零空间冗余度分析
正向运动学（FK，[`ttt/trajectory_controller.py#L86`](ttt/trajectory_controller.py#L86)）表示从 7 维关节空间到 3 维末端笛卡尔位置空间的非线性映射：
$$x_{\text{EE}} = f_{\text{FK}}(q) = \prod_{i=1}^7 T_{i-1}^i(q_i) \cdot \begin{bmatrix} 0 & 0 & 0 & 1 \end{bmatrix}^\top$$
末端微分运动速度与关节角速度的关系由雅可比矩阵 $J(q) \in \mathbb{R}^{3 \times 7}$ 联立：
$$\dot{x}_{\text{EE}} = J(q)\dot{q}$$
**冗余度理论**：由于自由度 $n = 7 > m = 3$（任务维度为三维空间点），雅可比矩阵存在维数为 $\dim(\mathcal{N}(J)) = 7 - 3 = 4$ 的零空间（Null Space）。存在投影算子 $N(J) = I - J^\dagger J$，机械臂可在保持末端绝对位置完全固定的前提下，产生 4 个自由度的自运动构型重组（Self-Motion），为全局优化算法提供了极其广阔的搜索寻优空间。

---

### 4.3 刚体动力学建模与阶梯 PD 闭环控制律（含指令自动执行机制）
代码位置：[`models/arm4/arm4.xml#L59`](models/arm4/arm4.xml#L59) 及执行模块 [`ttt/dynamics_simulator.py#L26`](ttt/dynamics_simulator.py#L26)

#### 1. 拉格朗日多刚体动力学方程
机械臂连杆刚体动力学系统由拉格朗日第二类方程推导得出：
$$M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = \tau$$
- $M(q) \in \mathbb{R}^{7 \times 7}$：广义惯性质量矩阵，表征关节加速度与惯性力的关联；
- $C(q, \dot{q})\dot{q} \in \mathbb{R}^7$：包含离心力与科里奥利力项；
- $g(q) = \frac{\partial V(q)}{\partial q} \in \mathbb{R}^7$：系统广义重力力矩项；
- $\tau \in \mathbb{R}^7$：执行器施加于各旋转副的广义驱动力矩。

#### 2. 隐式位置伺服 PD 控制律
MuJoCo `<position>` 原生驱动器在仿真步内执行闭环位置伺服：
$$\tau_i = \text{clamp}\Big(K_{p,i}(q_{\text{ref},i} - q_i) - K_{v,i}\dot{q}_i, \; \tau_{\min,i}, \; \tau_{\max,i}\Big)$$
- $q_{\text{ref},i}$ 为控制指令目标角度（弧度）；
- 力矩饱和区间限制为 $[\tau_{\min}, \tau_{\max}] = [-100\,\text{N}\cdot\text{m}, +100\,\text{N}\cdot\text{m}]$。

#### 3. 动力学阶梯刚度与阻尼匹配准则
单关节解耦二阶误差系统的无阻尼自然频率 $\omega_{n,i}$ 与阻尼比 $\zeta_i$ 为：
$$\omega_{n,i} = \sqrt{\frac{K_{p,i}}{I_{i,\text{eff}}}}, \quad \zeta_i = \frac{K_{v,i}}{2\sqrt{K_{p,i} \cdot I_{i,\text{eff}}}}$$
- **基座大臂（Joint 1~2）**：承载整臂质量，有效转动惯量 $I_{\text{eff}}$ 极大。配置高刚度 $K_p = 80.0, K_v = 8.0$，提供强大抗倾覆刚度与稳态重力支撑；
- **手腕末端（Joint 6~7）**：连杆质量仅为数十克，有效转动惯量极微小。工程设计**阶梯式刚度递减链**（$80 \rightarrow 80 \rightarrow 50 \rightarrow 30 \rightarrow 15 \rightarrow 10 \rightarrow 5$），使各轴阻尼比精确匹配临界阻尼（$\zeta \approx 1.0$），保证末端动作细腻柔顺无抖动。

#### 4. 收到关节角度改变指令后自动执行机制
在 [`ttt/dynamics_simulator.py#L104`](ttt/dynamics_simulator.py#L104) 中实现了高度封装的指令自动监听与执行管线：
- **单关节微调指令响应**：`set_target_joint_deg(idx, deg)`，对输入角执行 $q_{\min} \le q \le q_{\max}$ 物理硬限位投影截断后写入控制寄存器，后台 500 Hz 仿真循环在下一微秒步进中自动通过 PD 闭环驱动；
- **批量关节更新指令响应**：`set_target_joints_deg(degs)`，多关节目标向量整体校验截断并同步执行；
- **平滑轨迹流自动流式推进引擎**：`execute_trajectory_stream(trajectory_deg, dt)`，在独立后台线程中自动按插值周期依次向各执行器派发路标点并提供步骤回调，实现运动指令的无人值守平滑执行。

---

### 4.4 粒子群全局寻优逆运动学 (PSO-IK) 与限位全约束机制
代码位置：[`ttt/trajectory_controller.py#L35`](ttt/trajectory_controller.py#L35) 及核心求解器 [`ttt/trajectory_controller.py#L98`](ttt/trajectory_controller.py#L98)

#### 1. 非线性优化数学建模
传统牛顿拉夫逊逆解（Newton-Raphson IK）在面对非凸工作空间或奇异位型时极易发散。工程采用群体智能元启发式算法——粒子群优化算法（Particle Swarm Optimization, PSO），将逆运动学转化为高维受限全局寻优问题：
$$\min_{q \in \mathcal{Q}} \mathcal{F}(q) = \| f_{\text{FK}}(q) - x_{\text{target}} \|_2 + w_{\text{reg}} \| q - q_{\text{current}} \|_2$$
$$\text{s.t.} \quad q_{\min, i} \le q_i \le q_{\max, i}, \quad \forall i \in \{1, 2, \dots, 7\}$$

#### 2. 全流程关节限位与速度全约束机制
代码位置：[`ttt/trajectory_controller.py#L71`](ttt/trajectory_controller.py#L71)
- **关节物理硬限位截断 (Position Clamping)**：
  $$q \leftarrow \text{clip}(q, \; q_{\min}, \; q_{\max})$$
  在种群初始化、随机漂移以及粒子位置更新的每一个微步中强制实施边界投影截断，杜绝任何超限姿态；
- **最大角速度搜索截断 (Velocity Clamping)**：
  限制粒子速度为关节全行程的 20%（$v_{\max, i} = 0.20 \cdot (q_{\max, i} - q_{\min, i})$），防止粒子在高维搜索空间中跳跃震荡；
  $$v_i^{(k+1)} \leftarrow \text{clip}(v_i^{(k+1)}, \; -v_{\max, i}, \; +v_{\max, i})$$

#### 3. 混合种群初始化策略
针对机械臂构型连续性要求，采用 50/50 混合种群分布：
$$P_0 = \begin{bmatrix} P_{\text{global}} \\ P_{\text{local}} \end{bmatrix} \in \mathbb{R}^{N_p \times 7}$$
- **前半种群（50%）**：在 $[q_{\min}, q_{\max}]$ 空间超矩形内均匀采样，保证全局探索广度；
- **后半种群（50%）**：围绕当前位姿 $q_{\text{current}}$ 施加高斯扰动 $q \sim \mathcal{N}(q_{\text{current}}, \sigma^2 I)$ 并严格截断，保证求解结果与起始状态的邻近连续性。

#### 4. 惯性权重动态递减更新方程
采用线性递减惯性权重策略：
$$w(k) = w_{\text{start}} - (w_{\text{start}} - w_{\text{end}}) \cdot \frac{k}{K_{\max}}, \quad (0.9 \rightarrow 0.4)$$
粒子速度与位置更新状态方程为：
$$v_{i,d}^{(k+1)} = w(k) v_{i,d}^{(k)} + c_1 r_{1,d} \left( p_{\text{best}, i, d} - x_{i,d}^{(k)} \right) + c_2 r_{2,d} \left( g_{\text{best}, d} - x_{i,d}^{(k)} \right)$$
$$x_{i,d}^{(k+1)} = \text{clip}\left( x_{i,d}^{(k)} + v_{i,d}^{(k+1)}, \; q_{\min, d}, \; q_{\max, d} \right)$$
- 认知因子 $c_1 = 2.0$，社会因子 $c_2 = 2.0$，动态权衡个体经验与群体协作。

---

### 4.5 五次多项式平滑轨迹规划 (Quintic Trajectory)
代码位置：[`ttt/trajectory_controller.py#L213`](ttt/trajectory_controller.py#L213)

#### 1. $C^2$ 阶连续性边界条件设定
为了从起始关节角 $q_0$ 平滑过渡到最优逆解关节角 $q^*$，构造五次插值多项式 $q(t) = a_0 + a_1 t + a_2 t^2 + a_3 t^3 + a_4 t^4 + a_5 t^5$。设定起止两端速度、加速度均为零的严格边界约束：
$$\begin{cases}
q(0) = q_0, & q(T) = q^* \\
\dot{q}(0) = 0, & \dot{q}(T) = 0 \\
\ddot{q}(0) = 0, & \ddot{q}(T) = 0
\end{cases}$$

#### 2. 无量纲平滑基函数与轨迹插值
引入归一化无量纲时间标量 $\tau = \frac{t}{T} \in [0, 1]$，解算代数方程组得出唯一的五次多项式基函数：
$$s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$$
各关节空间轨迹插值方程为：
$$q(t) = q_0 + s\left(\frac{t}{T}\right) \cdot (q^* - q_0)$$
对时间的一阶、二阶导数分别为：
$$\dot{q}(t) = \frac{1}{T} \left( 30\tau^2 - 60\tau^3 + 30\tau^4 \right) (q^* - q_0)$$
$$\ddot{q}(t) = \frac{1}{T^2} \left( 60\tau - 180\tau^2 + 120\tau^3 \right) (q^* - q_0)$$
**力学平滑性证明**：$\dot{q}(0) = \dot{q}(T) = 0$ 且 $\ddot{q}(0) = \ddot{q}(T) = 0$，力矩指令导数（Jerk，加加速度）完全有界且平滑，彻底消除起止惯性冲击；同时在插值全周期执行 [`clamp_joints_deg`](ttt/trajectory_controller.py#L75) 物理限位约束，保证关节角 100% 运行于安全区域。

---

### 4.6 机器人柔顺控制与阻抗控制算法体系 (Compliance & Impedance Control)
代码位置：失重模式重力前馈补偿 [`ttt/dynamics_simulator.py#L347`](ttt/dynamics_simulator.py#L347)、交互外力扰动自适应顺应机制 [`ttt/dynamics_simulator.py#L354`](ttt/dynamics_simulator.py#L354)、2D 面板位姿双向回写同步 [`ttt/interaction_panel.py#L512`](ttt/interaction_panel.py#L512)、阶梯刚度驱动器配置 [`models/arm4/arm4.xml#L56`](models/arm4/arm4.xml#L56) 与软接触求解配置 [`models/arm4/arm4.xml#L51`](models/arm4/arm4.xml#L51)

#### 1. 传统刚性位置控制的局限与柔顺控制的物理本质
在纯刚性位置伺服控制下，机械臂将外界一切约束视为位置跟踪误差，驱动器输出力矩 $\tau = K_p (q_d - q)$ 会随微小的环境位移误差急剧放大。当机械臂末端接触刚性环境表面（如工件打磨、装配插孔或人机碰撞）时，微小的位置穿透 $\delta x$ 会激发出极大的法向排斥力 $F = K_{\text{env}} \delta x$，引发闭环高频振荡甚至导致工件压损、传感器过载乃至系统发散爆炸。
**柔顺控制（Compliance Control）的核心力学本质**：放弃对末端绝对几何位置的无限刚性追求，在末端位姿误差与外力之间主动建立一个**可控的动态力学映射关系**（如虚拟弹簧-阻尼-质量行为），使机械臂在受力时能够表现出预期的柔顺顺应特性。

#### 2. 主动柔顺控制 vs 被动柔顺控制
- **被动柔顺 (Passive Compliance)**：依靠机械硬件本身的物理柔性（如在末端安装远程中心顺应机构 RCC、橡胶衬垫、或关节串联弹性执行器 SEA）。响应带宽极高，但柔顺度一旦加工装配完成便不可在线调节；
- **主动柔顺 (Active Compliance)**：机械臂结构本身为高刚度构型，依靠关节力矩/末端六维力传感器反馈或动力学模型估计，在控制软件算法层构造闭环力/位动态交互关系，柔度参数软件完全可编程调优。

#### 3. 阻抗控制 (Impedance Control) 物理力学建模
由 Hogan 教授提出的阻抗控制旨在调节机械臂末端与环境交互时的“动态阻抗”（即输入运动偏差，输出交互力）。
其在笛卡尔空间的期望目标动力学行为被建模为一个经典的**二阶虚拟质量-阻尼-弹簧振子模型**：
$$M_d (\ddot{x} - \ddot{x}_d) + D_d (\dot{x} - \dot{x}_d) + K_d (x - x_d) = F_{\text{ext}}$$
- $M_d \in \mathbb{R}^{6 \times 6}$：目标虚拟惯量矩阵（Virtual Inertia）；
- $D_d \in \mathbb{R}^{6 \times 6}$：目标虚拟阻尼矩阵（Virtual Damping）；
- $K_d \in \mathbb{R}^{6 \times 6}$：目标虚拟刚度矩阵（Virtual Stiffness）；
- $x_d, \dot{x}_d, \ddot{x}_d$：标称期望运动轨迹；$x$ 为实际末端测量位姿；
- $F_{\text{ext}}$：末端受到的外界环境接触力。

结合机械臂的非线性刚体动力学模型 $M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = \tau + J^\top(q) F_{\text{ext}}$，通过雅可比矩阵转置映射，关节空间阻抗控制驱动力矩可设计为：
$$\tau = M(q) J^{-1}(q) \left[ \ddot{x}_d - M_d^{-1} \left( D_d (\dot{x} - \dot{x}_d) + K_d (x - x_d) - F_{\text{ext}} \right) - \dot{J}(q)\dot{q} \right] + C(q, \dot{q})\dot{q} + g(q) - J^\top(q) F_{\text{ext}}$$
当忽略虚拟惯量动态或采用准静态柔顺阻抗时，控制律简化为著名的**基于雅可比转置的刚度-阻尼阻抗控制律**：
$$\tau_{\text{ctrl}} = J^\top(q) \Big[ K_x (x_d - x) + D_x (\dot{x}_d - \dot{x}) \Big] + g(q)$$

#### 4. 导纳控制 (Admittance Control) 对偶拓扑
导纳控制与阻抗控制互为对偶（输入交互力，输出位置修正量）：
$$M_d \Delta\ddot{x} + D_d \Delta\dot{x} + K_d \Delta x = F_{\text{ext}}$$
通过积分器求解出位置修正量 $\Delta x$，生成修正后的位置指令 $x_{\text{cmd}} = x_d + \Delta x$，送入底层高增益位置伺服驱动器。
- **选型准则**：工业机械臂通常配备高减速比谐波/RV 减速机，关节摩擦力与倒驱阻力大，传统电机力矩伺服频宽受限，通常优先采用**外环导纳控制**；而协作机械臂（Direct Drive / Quasi-Direct Drive）具备高透明度力控带宽，优先采用**内环阻抗控制**。

#### 5. 零力示教与全重力补偿控制 (Zero-G Compliance)
代码位置：[`ttt/dynamics_simulator.py#L347`](ttt/dynamics_simulator.py#L347)
当将机械臂的虚拟刚度设定为零（$K_d = 0$）、虚拟惯量逼近本体惯量时，阻抗控制直接演化为**纯浮动零力重力补偿控制（Zero-G Floating Mode）**：
$$\tau_{\text{applied}} = g(q) = \text{data.qfrc\_bias}$$
$$\tau_{\text{net}} = \tau_{\text{applied}} - g(q) = 0$$
在控制循环中，控制器将位置伺服目标实时锁定为当前关节位置（$q_{\text{ctrl}} = q, \, q_{\text{target}} = q$），位置伺服输出力矩为零，消除弹簧恢复力；系统净广义力仅剩关节微小黏滞阻尼 $-B \dot{q}$。机械臂在任意空间构型下均处于随遇平衡，人手施加极轻微的外力即可克服残余阻尼任意拖动机械臂，松手即停，构成了直观的人工拖拽示教（Lead-through Teaching）基石。

#### 6. 3D 视窗交互外力扰动自适应柔顺与位姿动态回写机制
代码位置：[`ttt/dynamics_simulator.py#L354`](ttt/dynamics_simulator.py#L354) 与 [`ttt/interaction_panel.py#L512`](ttt/interaction_panel.py#L512)
在常规受控模式（Manual 模式）下，当用户在 3D 视窗中强力拖拽连杆（`viewer.perturb.active != 0`）时，为防止传统高刚度 PD 伺服与外力激烈抗衡产生高频震颤或数值发散，系统内置了**外力顺应与动态位姿回写算法**：
- **扰动顺应状态切换**：当检测到外部强力拖拽时，控制器主动激活全重力补偿前馈 $\tau_{\text{applied}} = \text{data.qfrc\_bias}$，并将受力被迫转动的当前实际位置 $q_{\text{current}}$ 实时赋值给控制目标寄存器：
  $$\tau_{\text{applied}}[:] = \text{data.qfrc\_bias}[:]$$
  $$q_{\text{ctrl}}[:] = q_{\text{current}}[:], \quad q_{\text{target}}[:] = \text{rad2deg}(q_{\text{current}}[:]) \implies \tau_{\text{PD}} \to 0$$
- **UI 状态双向闭环回写**：[`ttt/interaction_panel.py#L512`](ttt/interaction_panel.py#L512) 在外力拖拽期间，以 20 Hz 刷新率实时将仿真层被拖动后的新关节角度回写至 2D 控制面板的各个滑动条与数值标签，松手后机械臂无缝定格在新姿态，实现完整的人机物理交互闭环。

#### 7. 关节阶梯虚拟弹性配置与笛卡尔空间等效柔度椭球
代码位置：[`models/arm4/arm4.xml#L56`](models/arm4/arm4.xml#L56)
在机械臂底层驱动器设计中，并未采用传统的全局统一刚度，而是根据各关节转动惯量沿连杆链的分布，设计了**阶梯渐降虚拟弹性参数**：
$$K_q = \text{diag}([80.0, \, 80.0, \, 50.0, \, 30.0, \, 15.0, \, 10.0, \, 5.0]) \, (\text{N}\cdot\text{m/rad})$$
$$D_q = \text{diag}([8.0, \, 8.0, \, 5.0, \, 3.0, \, 2.0, \, 1.0, \, 0.5]) \, (\text{N}\cdot\text{m}\cdot\text{s/rad})$$
根据虚功原理与雅可比矩阵映射，关节空间虚拟弹性在笛卡尔末端诱导出的等效笛卡尔柔度矩阵（Compliance Matrix $C_x$）与刚度矩阵（Stiffness Matrix $K_x$）满足：
$$C_x = J(q) K_q^{-1} J^\top(q) \in \mathbb{R}^{6 \times 6}, \quad K_x = C_x^{-1} = \left( J(q) K_q^{-1} J^\top(q) \right)^{-1}$$
- **物理响应机理**：根部 Joint 1 & 2 具备大刚度（$80.0\,\text{N}\cdot\text{m/rad}$），保障了机械臂大范围运动时抗重力下垂的静态刚度；末端 Joint 6 & 7 具备微小刚度（$10.0 \sim 5.0\,\text{N}\cdot\text{m/rad}$），使末端柔度椭球在接触方向具备显著的被动缓冲变形能力，极大抑制了末端冲击力。

#### 8. MuJoCo 隐式求解器接触正规化与软接触动力学
代码位置：[`models/arm4/arm4.xml#L51`](models/arm4/arm4.xml#L51)
- **隐式快速积分器 (`integrator="implicitfast"`)**：MuJoCo 在 500 Hz 积分循环中显式计算接触力与阻尼力对速度的雅可比导数矩阵 $\partial f / \partial v$，将高刚度弹性与阻尼内嵌于特征系统矩阵求解中，在存在刚性接触冲击或外力突变时保持无条件数值稳定性；
- **弹簧-阻尼约束正规化 (`solref="0.01 1.0" solimp="0.9 0.95 0.001"`)**：MuJoCo 不采用纯刚性不可穿透硬接触，而是通过时间常数 $\tau = 0.01\,\text{s}$ 与阻尼比 $\zeta = 1.0$ 的临界阻尼二阶弹簧模型软化接触力学，消除法向冲击时的力奇异性。

#### 9. 力位混合控制 (Hybrid Force/Position Control)
由 Raibert 与 Craig 提出的力位混合控制，利用空间正交投影选择矩阵 $S = \text{diag}([s_1, s_2, \dots, s_6])$（$s_i \in \{0, 1\}$），将 6 自由度空间严格解耦为互补正交的两个子空间：
- **位置控制子空间**：沿约束切向施加位置闭环，控制算子为 $S$；
- **力控制子空间**：沿约束法向施加力闭环，控制算子为 $I - S$；
总广义力矩指令为：
$$\tau = J^\top(q) \left[ S \cdot F_{\text{position}} + (I - S) \cdot F_{\text{force}} \right] + g(q)$$
确保在不破坏工件表面的前提下实现高精度轮廓跟踪（如曲面抛光打磨、机器人超声波探伤等）。

---

---

### 4.7 强化学习点位控制与逆运动学解算架构 (PPO 智能体与马尔可夫决策过程 MDP)
架构设计全案文档：[`ttt/PPO/README.md#L1`](ttt/PPO/README.md#L1)；底层动力学执行器：[`models/arm4/arm4.xml#L59`](models/arm4/arm4.xml#L59)；场景目标小球：[`models/arm4/scene.xml#L18`](models/arm4/scene.xml#L18)；环境封装代码：[`ttt/PPO/arm_env.py#L31`](ttt/PPO/arm_env.py#L31)；PPO 算法核心：[`ttt/PPO/ppo_agent.py#L31`](ttt/PPO/ppo_agent.py#L31)；训练可视化主引擎：[`ttt/PPO/train.py#L46`](ttt/PPO/train.py#L46)；3D 交互推断程序：[`ttt/PPO/test.py#L29`](ttt/PPO/test.py#L29)；模型轻量化导出：[`ttt/PPO/export_onnx.py#L40`](ttt/PPO/export_onnx.py#L40)

针对 7 自由度机械臂从任务空间（目标小球 $p_{\text{target}}$ 及期望姿态）到关节驱动空间（7-DOF 广义坐标 $q$）的高度非线性逆映射与动态闭环伺服难题，系统已完整实现并验证了**近端策略优化 (Proximal Policy Optimization, PPO)** 强化学习求解架构。系统严格秉承**“坚决不重复造轮子，全面复用并通用化增强现有工程资产”**原则，打通高层智能逆解规划与底层刚体物理伺服。

#### 1. 马尔可夫决策过程 (MDP) 的数学本质与物理完备性
强化学习基石建立在无后效性（Markov Property）之上：
$$P(s_{t+1} \mid s_t, a_t, s_{t-1}, a_{t-1}, \dots) = P(s_{t+1} \mid s_t, a_t)$$
- **为什么必须构建 MDP**：贝尔曼递归方程 $V(s) = \mathbb{E}[r + \gamma V(s')]$、优势估计 GAE 与策略梯度定理均严格依赖马尔可夫假设。满足马尔可夫性后，策略网络 $\pi_\theta(a_t|s_t)$ 无需使用参数沉重且延迟高的循环网络 (RNN/LSTM)，仅凭前馈多层感知机 (MLP) 即可在亚毫秒级完成实时闭环推断；
- **物理观测完备性设计**：多刚体运动遵循二阶动力学方程 $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$。若状态仅包含位置 $q$，相同位置下静止与高速运动的演变截然不同（丢失惯性信息导致非马尔可夫）。因此，状态必须整合**广义坐标 $q$、广义速度 $\dot{q}$、末端位姿误差 $\Delta p$ 与上一拍控制动作 $a_{t-1}$**，构成动力学推演的最小充分完备集。

#### 2. 方案 B：逆运动学与关节驱动彻底解耦（拒绝重复造轮子）
系统采用**增量式关节位置残差动作空间**（代码实现见 [`ttt/PPO/arm_env.py#L196`](ttt/PPO/arm_env.py#L196)）：
$$a_t \in [-1, 1]^7 \implies q_{\text{cmd}, t} = \text{clip}\left( q_t + \Delta q_{\max} \cdot a_t, \, q_{\min}, \, q_{\max} \right)$$
- **分层解耦拓扑**：
  - **高层脑区（PPO 智能体）**：专注解决笛卡尔空间到关节构型的非线性逆解 (IK) 映射，自适应避开奇异点与限位；
  - **底层小脑（MuJoCo 驱动器）**：直接复用 [`models/arm4/arm4.xml#L59`](models/arm4/arm4.xml#L59) 中已精确标定的 7 轴阶梯 PD 控制器（$K_p=80\sim 5, K_v=8\sim 0.5$），自动完成重力平衡与动力学高频跟踪；
- **免于重新造轮子**：底层无需重新推导复杂的重力前馈矩阵与电机力矩伺服，直接复用既有成熟控制系统。

#### 3. 姿态控制需求深度剖析与双模式支持 (Position vs. Orientation)
- **模式 A【3-DOF 纯位置点位控制 (Position-Only)】**：
  - 任务：末端以任意构型平稳到达目标小球，充分释放 $7 - 3 = 4$ 维零空间自运动冗余，收敛极快；
  - 状态空间：$\mathcal{S} \in \mathbb{R}^{31}$，包含 $\bar{q}(7), \dot{\bar{q}}(7), p_{\text{ee}}(3), p_{\text{target}}(3), \Delta p(3), d(1), a_{t-1}(7)$；
- **模式 B【6-DOF 全位姿空间控制 (Position + Orientation)】**：
  - 任务：末端到达目标点的同时，末端工具轴需以指定姿态（如垂直向下对准靶球）精准对齐；
  - 姿态角误差数学建模（四元数测地线空间角距离）：
    $$\theta_{\text{err}} = 2 \arccos\left( \min(1.0, \, |q_{\text{ee}}^\top q_{\text{target}}|) \right) \in [0, \pi]$$
  - 状态空间扩充至 36 维（增加四元数 $q_{\text{ee}}$ 与角误差 $\theta_{\text{err}}$）；并在奖励函数中增设姿态对齐项：$r_{\text{ori}} = - w_{\text{ori}} \theta_{\text{err}} + w_{\text{exp,ori}} \exp\left( - \frac{\theta_{\text{err}}^2}{2\sigma_{\text{ori}}^2} \right)$。

#### 4. 复合物理引导奖励函数与近场制动机制
代码实现：[`ttt/PPO/arm_env.py#L210`](ttt/PPO/arm_env.py#L210)
$$R(s_t, a_t) = r_{\text{dist}} + r_{\text{well}} + r_{\text{brake}} + r_{\text{reach}} + r_{\text{smooth}} + r_{\text{energy}} + r_{\text{limit}} + r_{\text{ori}} + r_{\text{bonus}}$$
- **多尺度连续引力势阱**：$r_{\text{dist}} = - 1.5 d_t + 3.0 \exp\left( - \frac{d_t^2}{2 \sigma_{\text{mid}}^2} \right) + 6.0 \exp\left( - \frac{d_t^2}{2 \sigma_{\text{fine}}^2} \right)$（其中 $\sigma_{\text{mid}}=80\,\text{mm}, \sigma_{\text{fine}}=35\,\text{mm}$），平滑衔接中程向心牵引与终端微观深水区，彻底消除 40~80mm 的奖励平原；
- **近场主动动力学制动阻尼**：$r_{\text{brake}} = - 0.25 (1 - d_t/0.08) \|\dot{\bar{q}}\|_2^2$（当 $d_t < 80\,\text{mm}$ 时激活），离目标越近越严厉抑制关节角速度，强迫机械臂减速刹车，根除冲刺掠过目标后的动量甩飞 (Flyby & Overshoot)；
- **终端多级阶梯跃增与达标早停**：突破 40mm (+2)、25mm (+3)、15mm 工业高精达标带 (+5)、10mm 超高精带 (+10)；连续 8 步稳态悬停直接触发成功早停大额成就奖励 (+30)；
- **机构平滑度与能耗惩罚**：$r_{\text{smooth}} = - 0.20 \|\Delta a_t\|_2^2 - 0.05 \|\dot{\bar{q}}_t\|_2^2$ 压制动作剧烈抖动；
- **软限位势能屏障柔化**：$r_{\text{limit}} = - 0.8 \sum_{i=1}^7 \max\left( 0, \, |\bar{q}_i| - 0.92 \right)^2$ 构建适度二次虚拟斥力，避免智能体在工作空间边界过早畏缩。

#### 5. 双通道实时训练可视化体系 (Live Visualization Dashboard)
代码实现：[`ttt/PPO/train.py#L46`](ttt/PPO/train.py#L46)
- **通道 A：Matplotlib 实时 4 折线动态监控看板**：
  在训练期间实时弹出独立可视化窗口，多子图流式呈现：
  1. *回合累计奖励*（原始奖励与最近 20 回合平滑均值）；
  2. *末端毫米级稳态定位误差*（含 15mm 绿色达标基准线，实时观察误差自 300mm 坠降至 5mm 的收敛全过程）；
  3. *任务达标成功率曲线*（0% ~ 100% 跃升趋势）；
  4. *Actor 策略损失与 Critic 价值损失曲线*；
- **通道 B：MuJoCo 3D 物理视窗实时推断与交互跟随**：
  代码实现：[`ttt/PPO/test.py#L29`](ttt/PPO/test.py#L29)
  用户在 3D 物理视窗中可通过鼠标任意拖拽红色目标小球（`Ctrl + 右键`），7 自由度机械臂将在 50Hz 闭环控制频宽下实时自主逆解并动态追随小球移动。

#### 6. 现有文件复用与系统调用依赖拓扑树 (Architecture Call Tree)
```text
[train.py / test.py] (训练引擎与交互推断)
        │
        ▼ 调度与交互
  [arm_env.py] (Gymnasium 标准接口环境)
        │
        ├──► 100% 复用与增强: [dynamics_simulator.py#L389] (提供 step_headless / reset_headless 接口)
        │            │
        │            └──► 装载并驱动: [models/arm4/scene.xml & arm4.xml] (唯一物理源)
        │
        └──► 100% 复用: [trajectory_controller.py#L86] (提供正运动学 FK 校验与 PSO-IK 对标基准)
```

#### 7. 增量断点续训与参数持续累积优化机制
代码实现：[`ttt/PPO/train.py#L220`](ttt/PPO/train.py#L220) 与 [`ttt/PPO/ppo_agent.py#L255`](ttt/PPO/ppo_agent.py#L255)
- **参数记忆与自动承接**：系统在训练启动时自动检索并加载上次训练生成的 `latest_model.pt`（或 `best_model.pt`），自动继承全部网络权重，**绝不从零重训**；
- **优化器动量与方差矩完整复原**：完整加载 Adam 优化器的内部状态（一阶动量 $m_t$ 与二阶方差矩 $v_t$），避免优化器重置引起的学习率剧烈震荡与策略破坏；
- **状态元数据连续累积**：自动继承全局累计步数、训练回合、历史最优平均定位误差与课程学习阶段（如已晋级阶段 2 则绝不退化至阶段 1）；每次训练得到新成果后自动覆写更新，供下次随时无缝继续优化。


### 4.8 最大熵离线强化学习连续控制架构：SAC 智能体 (Soft Actor-Critic)
架构设计全案文档：[	tt/SAC/README.md#L1](ttt/SAC/README.md#L1)；底层动力学执行器：[models/arm4/arm4.xml#L59](models/arm4/arm4.xml#L59)；场景目标小球：[models/arm4/scene.xml#L18](models/arm4/scene.xml#L18)；独立环境封装：[	tt/SAC/arm_env.py#L31](ttt/SAC/arm_env.py#L31)；SAC 核心算法引擎：[	tt/SAC/sac_agent.py#L31](ttt/SAC/sac_agent.py#L31)；持续训练主引擎：[	tt/SAC/train.py#L46](ttt/SAC/train.py#L33)；3D 交互推断程序：[	tt/SAC/test.py#L29](ttt/SAC/test.py#L34)；模型轻量化导出：[	tt/SAC/export_onnx.py#L35](ttt/SAC/export_onnx.py#L36)

针对 7 自由度机械臂连续动作空间高精度点位到达任务，系统全新设计并适配了**完全独立于 PPO 的软行动者-评判网络 (Soft Actor-Critic, SAC)** 智能求解体系。该体系源自 ICML 经典成果（Haarnoja et al.），基于伯克利工业机器人控制标准架构，在保证极致样本利用率与探索鲁棒性的同时，面向 **NVIDIA GeForce RTX 3060** 提供了全链路 CUDA 加速与无限制步数持续训练支持。

#### 1. 最大熵强化学习数学本质与鲁棒性机理
传统强化学习仅追求累积奖励最大化，而在具有逆运动学冗余多解性的 7-DOF 机械臂中极易收敛至边界或奇异构型。SAC 在目标函数中引入香农微分熵 $\mathcal{H}(\pi(\cdot|s_t)) = \mathbb{E}_{a \sim \pi}[-\log \pi(a|s_t)]$：

J(\pi) = \sum_{t=0}^{\infty} \mathbb{E}_{(s_t, a_t) \sim 
ho_\pi} \left[ \gamma^t \Big( r(s_t, a_t) + lpha \mathcal{H}(\pi(\cdot | s_t)) \Big) 
ight]

- **探索度最大化**：策略在尝试触达目标的同时尽可能保持动作的随机探索，使机械臂自发保留多种等效姿态解，遇外界阻抗或限位干涉时具备无感顺应脱困能力；
- **消除局部伪极值**：微分熵惩罚单点尖锐分布，使得策略能量面极其宽平，消除策略崩溃风险。

#### 2. 对角高斯策略重参数化采样与 Tanh 雅可比修正
代码实现：[	tt/SAC/sac_agent.py#L182](ttt/SAC/sac_agent.py#L77)
为了实现连续动作端到端误差反向传播，引入高斯分布重参数化技巧 (Reparameterization Trick)：

u = \mu_	heta(s) + \sigma_	heta(s) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)

为保证输出关节增量指令严格处于物理有界区间 $[-1, 1]$，施加双曲正切非线性变换  = 	anh(u)$。根据多维概率密度微分守恒定律，引入雅可比行列式对数似然修正：

\log \pi_	heta(a|s) = \sum_{i=1}^7 \log \mathcal{N}\left( u_i; \mu_i(s), \sigma_i^2(s) 
ight) - \sum_{i=1}^7 \log \left( 1 - 	anh^2(u_i) + \epsilon_{	ext{num}} 
ight)

#### 3. 剪裁双 Q 估计 (Clipped Double-Q) 与目标贝尔曼求解
代码实现：[	tt/SAC/sac_agent.py#L308](ttt/SAC/sac_agent.py#L116)
并行训练两套评判网络 {\phi_1}(s, a)$ 与 {\phi_2}(s, a)$，从重放池采样构建软贝尔曼目标：

y = r + \gamma (1 - d) \left( \min_{j=1,2} Q_{ar{\phi}_j}(s', 	ilde{a}') - lpha \log \pi_	heta(	ilde{a}' | s') 
ight), \quad 	ilde{a}' \sim \pi_	heta(\cdot | s')

通过取下界 $\min(Q_1, Q_2)$ 彻底根除传统 Q-Learning 的正向高估偏置，保证价值函数单调收敛。

#### 4. 对偶梯度下降自动熵温度 α 调节 (Automatic Temperature Tuning)
代码实现：[	tt/SAC/sac_agent.py#L330](ttt/SAC/sac_agent.py#L155)
摒弃经验人工调参，将熵约束转化为拉格朗日乘子对偶极小化问题，设定目标熵 $ar{\mathcal{H}} = -\dim(\mathcal{A}) = -7.0$：

\mathcal{L}(lpha) = \mathbb{E}_{a_t \sim \pi_	heta} \left[ -lpha \cdot \Big( \log \pi_	heta(a_t|s_t) + ar{\mathcal{H}} \Big) 
ight]

在训练中依据实时采样对数概率密度与目标熵的残差动态修正 $lpha$，初期自发维持高熵探索，后期精确定位时自动退火至微小熵温以强化稳态悬停。

#### 5. Polyak 目标网络连续软更新
代码实现：[	tt/SAC/sac_agent.py#L340](ttt/SAC/sac_agent.py#L155)
采用指数移动平滑更新目标网络权重：

ar{\phi}_j \leftarrow (1 - 	au) ar{\phi}_j + 	au \phi_j, \quad 	au = 0.005

#### 6. 无限制步数持续训练与 RTX 3060 硬件加速
代码实现：[	tt/SAC/train.py#L225](ttt/SAC/train.py#L33)
- **无限制训练机制**：训练循环默认 --total_steps 0，不设人工步数截断，智能体在 RTX 3060 上全速吞吐迭代；支持随时键入 Ctrl+C 触发安全保护中断，即时归档当前权重与高清遥测折线看板；
- **全独立架构**：从环境定义、网络拓扑到训练入口完全解耦自闭环，双轨运行互不干扰。

---

## 5. 交互控制面板与 3D 视窗操作
> 独立交互控制面板程序：[`ttt/interaction_panel.py#L46`](ttt/interaction_panel.py#L46)

系统实现了 3D 物理视窗与 2D 独立悬浮面板的双向通信与实时数据流联动：

### 5.1 空间目标小球 3D 操控区
代码位置：[`ttt/interaction_panel.py#L196`](ttt/interaction_panel.py#L196)
- **三轴步进微调按钮**：针对 X（前后）、Y（左右）、Z（垂直）三个坐标轴，分别提供 `[-5cm] [-1cm] [+1cm] [+5cm]` 专属步进按钮，点击即可实时调整空间小球坐标；
- **目标小球一键复位**：点击 `[🎯 靶点复位 (默认 0.35, 0, 0.55)]`，小球立刻恢复至初始基准位置；
- **随机靶点压力测试**：点击 `[🎲 随机靶点 (泛化测试)]`，系统在机械臂前向灵巧工作空间内随机重置小球位置，供随时检验全局逆解求解性能；
- **3D 视窗双向联动**：在 3D 视窗中双击目标红球并按住 `Ctrl + 右键` 拖动时，面板上的 X/Y/Z 坐标读数将毫秒级同步回显。

### 5.2 运行模式切换
- **手动控制模式 (Manual)**：使用面板上的 7 轴滑动条或 `[-10°] [-1°] [+1°] [+10°] [0°]` 微调按钮精确操纵每个关节；
- **自动正弦演示 (Sine)**：机械臂各关节自动呈现平滑的正弦往复舞动动作；
- **失重漂浮模式 (Zero-G)**：全重力前馈补偿，机械臂呈现完全失重的主动柔顺状态，可被鼠标或外力任意拨动。

### 5.3 姿态预设按键与算法调用
- **`[🏠 全部归零 (0°)]`**：所有关节回到初始直立零位；
- **`[🦾 工作就绪姿态 (Ready)]`**：大臂、肘部与手腕自然弯曲，进入标准就绪状态；
- **`[📦 折叠姿态 (Fold)]`**：机械臂紧凑折叠，基座抬高设计保证末端绝不触地；
- **`[🦾 一键对准预设 (Aim)]`**：调用人工调校的标准前伸对准姿态；
- **`[🧬 粒子群 (PSO) 智能逼近]`**：[`ttt/interaction_panel.py#L441`](ttt/interaction_panel.py#L441) 唤起后台异步线程，调用轨迹控制器全流程约束寻优，并由动力学执行引擎自动平滑流式推进。

---

## 6. 系统模块解耦设计与项目目录结构

```text
machinearm/
├── AGENTS.md                          # 机械臂仿真工程开发规范与交付标准
├── README.md                          # 【本文档】系统全局完整理论与架构说明手册
├── clean_unused.bat                   # 旧版废弃工程包一键清理脚本
├── arm4/                              # 最新机械臂 ROS 原始包 (URDF & STL)
├── models/                            # 转换优化后的 MuJoCo 原生仿真工程目录
│   └── arm4/
│       ├── scene.xml                  # 包含地面、灯光与目标红球的完整仿真场景
│       ├── arm4.xml                   # 机械臂本体 MJCF 定义与执行器配置
│       └── meshes/*.obj               # 经二次曲面减面优化后的轻量化网格
├── converter/                         # 模型转换工具目录
│   ├── converter.py                   # 核心转换处理脚本
│   ├── view.py                        # 交互仿真查看器
│   └── README.md                      # 转换工具说明文档
└── ttt/                               # 核心仿真控制系统代码目录
    ├── trajectory_controller.py       # [核心解耦模块 1] 轨迹控制模块：PSO-IK + 限位全约束 + 五次多项式平滑规划
    ├── dynamics_simulator.py          # [核心解耦模块 2] 动力学执行模块：刚体力学建模 + 阶梯 PD + 柔顺控制 + 指令自动执行
    ├── interaction_panel.py           # [核心解耦模块 3] 交互面板模块：独立 2D 悬浮 Tkinter 人机交互程序 (含小球 3D 操控)
    ├── main.py                        # 系统总成装配入口 (协调启动三大核心模块)
    ├── PPO/                           # [强化学习子工程 1] 基于 PPO 的 7-DOF 点位逆解与控制 (在线策略)
    │   ├── README.md                  # PPO 完整数理推导、MDP 模型与架构设计说明书
    │   ├── arm_env.py                 # MuJoCo 强化学习标准交互环境 (Gymnasium 接口)
    │   ├── ppo_agent.py               # Actor-Critic 高斯策略网络与 PPO-Clip 优化器
    │   ├── train.py                   # GPU 加速训练与断点续训引擎
    │   ├── test.py                    # 3D 交互式推断验证与误差评估脚本
    │   ├── export_onnx.py             # ONNX 轻量化权重导出工具
    │   ├── checkpoints/               # 训练权重存储目录 (*.pt, *.onnx)
    │   └── logs/                      # 训练损失、奖励曲线与事件日志
    └── SAC/                           # [强化学习子工程 2] 基于 SAC 的最大熵连续动作控制 (离线策略，RTX 3060)
        ├── README.md                  # SAC 核心数理推导、双 Q 剪裁与超参调优手册
        ├── arm_env.py                 # 独立 7-DOF 机械臂多尺度引力势阱环境 (Gymnasium 接口)
        ├── sac_agent.py               # 重参数化高斯策略、双 Q 评判器与自动熵温调节器
        ├── train.py                   # 无限制步数持续训练主引擎 (双轴实时动态折线看板)
        ├── test.py                    # 3D 交互动态跟随验证 (鼠标拖动小球闭环跟踪)
        ├── export_onnx.py             # 策略网络 ONNX 格式轻量化导出工具
        ├── train_sac.bat              # Windows 一键无限制持续训练脚本 (GBK 编码)
        └── test_sac.bat               # Windows 一键 3D 交互视窗运行脚本 (GBK 编码)
```

---

## 7. 模型轻量化与转换工具链 (converter)

工程内包含完整的工业级 ROS URDF/STL 到 MuJoCo MJCF/OBJ 的自动化转换与轻量化管线：
- **二次曲面误差度量网格化简 (Fast-Quadric Mesh Simplification)**：针对原始 SolidWorks 导出的超大体积高多边形 STL（单个文件数十 MB），通过构建顶点二次误差张量矩阵 $Q = \sum (p^\top v + d)^2$，在严格保持外形法线轮廓的前提下削减 75% 冗余三角形面片，使碰撞检测计算复杂度由 $O(N_{\text{face}}^2)$ 下降 93.75%；
- **惯量椭球对角正定校验**：自动验证并修正刚体惯量张量的主轴对角化与正定条件，彻底杜绝仿真启动时的奇异发散。

---

## 8. 常见问题与调试指南 (FAQ)

### Q1: 仿真刚启动时机械臂为什么不会“爆炸”飞走？
- **原因**：工业装配体在轴承配合处必然存在微小的几何公差穿透。本项目在 [`models/arm4/arm4.xml#L2`](models/arm4/arm4.xml#L2) 中将所有几何体的碰撞关系设置为只与地面发生接触（`contype="1" conaffinity="0"`），彻底关闭了连杆之间的自碰撞计算，保证了运动学稳定。

### Q2: 为什么机械臂折叠时末端不会扎入地下？
- **原因**：在 [`models/arm4/scene.xml#L14`](models/arm4/scene.xml#L14) 中配置了高度为 0.35m 的安装支撑圆柱（`pedestal`），基座坐标提升至 $Z = 0.35\,\text{m}$，使折叠状态时末端与地面始终保持充足安全距离。

### Q3: 在 VS Code 中如何点击 Markdown 文档超链接跳转到对应代码指定行？
- **原生预览模式（免装插件，最推荐）**：
  - 在 VS Code 中打开 `README.md`，按 `Ctrl + Shift + V`（或点击右上角“打开侧边预览”图标 `Ctrl + K V`）；
  - 在预览视图中，直接鼠标左键单击任意形如 [`ttt/trajectory_controller.py#L35`](ttt/trajectory_controller.py#L35) 的代码超链接，VS Code 会无缝跳转至对应脚本文件与目标行。
- **源码编辑模式直达方案**：
  - 安装 VS Code 扩展市场插件 `Open file from path`（ID: `anweber.vscode-open-file-from-path`）；
  - 光标置于超链接内按下 `Alt + D` 即可跳转。

## 源程序仓库交付范围

本仓库仅收录 Python 源程序、批处理脚本及相关说明文档；范围由 [.gitignore:1](.gitignore#L1) 的白名单控制。核心入口见 [ttt/main.py:1](ttt/main.py#L1)，转换工具见 [converter/converter.py:1](converter/converter.py#L1)。

依赖库、安装包、缓存、日志、训练检查点、导出权重、模型与网格资源不纳入版本管理。本地文件保留，不因 Git 忽略规则而删除。此源码副本不是完整的可直接运行发行包；运行时仍需在本地准备 arm4 模型及程序引用的资源，唯一有效主模型保持为 arm4。

本次仓库准备未下载任何软件或依赖。后续如需下载，下载文件仅保存于本工程目录内部，依赖安装包与缓存统一放入工程内的 .cache 目录，并保持不上传。Python 运行环境沿用 Anaconda t88。本次未改动动力学、运动学、控制算法或物理参数。

### 工程内便携 Git

本机原有 Espressif Git 缺少 HTTPS remote helper，因此仓库上传工具采用 Git for Windows 官方发布的 MinGit 便携版。下载压缩包保存在 `.cache/git-portable.zip`，解压文件保存在 `.cache/git-portable/`，不安装到系统目录，也不修改系统 PATH。官方来源为 https://github.com/git-for-windows/git/releases/latest 。上述下载文件与工具均受 [.gitignore:1](.gitignore#L1) 排除，不随源程序上传；删除该缓存后不影响已保存的源码，但再次使用此便携工具需重新准备。
当前准备状态：便携 Git 下载尝试因网络连接被重置而失败，尚未成功安装或验证；上述路径为预定存放位置。源码已在本地建立提交，远程推送尚未完成。
