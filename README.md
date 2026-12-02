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

### Control Arm 工作台

工作台的界面、算法、状态与执行文件按功能列在 [Control Arm 数据流与实现](control-arm/README.md#数据流与实现)。鼠标按键、PSO 开始及双目框选顺序见 [PSO 目标球与双目框选](control-arm/README.md#pso-目标球与双目框选)。

Control2 提供实机关节控制和只读姿态标定。从 [control2/start.bat:1](control2/start.bat#L1) 选 **1** 或 **2**，或从 Control Arm 选 **8** 或 **7**。两者共享 H7 串口解析和场景标定档案。 关节控制显示具体使能条件，各轴在首次设角前目标随实测。 [Control2 数据流与实现](control2/README.md#数据流与实现)

Control2 在默认双臂夹爪场景中可用原版达妙 H7 逐轴控制。先从菜单 **2** 连接对应 COM，验证姿态映射并保存本地上下限和安全余量，释放串口后从菜单 **1** 重连。原版使用 USB 序列号匹配档案、`0x81` 反馈和 `0x01` 使能，扩展版使用 `0x84` 反馈和受保护指令。顶部单独显示板端 Flash 回读、上位机限幅和待验证轴，应答和轴状态都确认后开放目标滑块。实机串口可用诊断入口核对心跳、状态、Flash 与逐轴命令的拒绝应答。[control2/h7_link.py:51](control2/h7_link.py#L51) · [Control2 数据流与实现](control2/README.md#数据流与实现) · [实机发送和应答核验](control2/README.md#实机发送和应答核验)

从 `control-arm/start.bat` 选 **4 → 1** 进入 `arm4` 单臂实机。在硬件页选实际 COM 并连接。原版 H7 的 `0x81` 反馈支持查看原始角与三维姿态。带身份和 CAN 年龄的 `0x84` 支持工作台运动。需要运动时，连接并核验设备档案，加载已有标定或保存 H7 运动标定，再确认零位、使能所需轴并提交目标。选 **4 → 2** 或 **1 → 3** 进入 `arm4_final_gripper` 双臂实机，分别加载两臂标定，双臂运动使用两侧新鲜反馈。[control-arm/start.bat:94](control-arm/start.bat#L94) · [实机操作说明](control-arm/README.md#实机连接标定与存零) · [固件协议](control-arm/firmware/README.md#串口协议)

在「标定 → 达妙 H7 板卡 Flash 标定」查看当前下垂零偏、极性和逐轴软限位。使用 `0x84` 的板卡可在登记后从工作台写入标定，等待 ACK 和匹配回读，确认三维模型已更新。原版 H7 继续由达妙网页写入，关闭网页串口后在工作台重新连接读取。部分轴反馈无效时，视口列出轴号，硬件表标记 CAN 离线。[H7 操作](control-arm/README.md#达妙-h7-板卡-flash-标定) · [H7 数据流](control-arm/README.md#数据流与实现)

单臂实机加载现有标定并同步姿态后，进入「空间 → PSO → 手动 XYZ／目标球」。拖动蓝球会同步更新 XYZ。确认零位、使能所需轴并点「开始跟踪」后，继续拖球可在线更新实体臂的目标。反馈过期时停止跟踪，恢复同步后需重新开始。[单臂实机拖球](control-arm/README.md#pso-目标球与双目框选) · [control-arm/control_arm/runtime.py:751](control-arm/control_arm/runtime.py#L751)

菜单 **3** 打开双臂仿真。左侧三维视口显示相机和黄色感知球，右侧上下排列左右 RGB。框选并定位成功后显示同帧真值、解算坐标、差值范数、检测置信度和青色目标框。 [control-arm/control_arm/pages.py:1026](control-arm/control_arm/pages.py#L1026)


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

达妙 Flash 映射直接使用板卡下垂零偏 $m_0$ 和极性 $s$，`arm4` 的参考角 $q_0=(-69,-88,0,0,0,0,0)^\circ$，倍率 $r=1$。实时角和运动档案都按 $q=q_0+(m-m_0)/(sr)$ 换算。运动时对换算后的电机角端点排序，得到关节行程 $[q_{\min},q_{\max}]$。电机角端点取该板卡当前 Flash 限位，手动档案取实测电机行程与板端限位的交集。关节控制、PSO 和串口编码使用区间 $[q_{\min}+\delta,q_{\max}-\delta]\cap[q_{\mathrm{MJCF,min}},q_{\mathrm{MJCF,max}}]$，其中 $\delta$ 为关节制动余量。[control-arm/control_arm/hardware.py:39](control-arm/control_arm/hardware.py#L39)

内置 `arm4` 实机场景按达妙网页的单臂安装方式横装基座。网页使用 Y 轴向上，换成工作台 Z 轴向上后，底座旋转为 $R_x(90^\circ)R_y(90^\circ)$，原点为 $(0,0,0.62)\,\mathrm m$。世界坐标中的模型、TCP 和 PSO 使用同一个基座变换。已有以旧竖装场景记录的世界 XYZ 目标需重新量取。纯仿真按 MJCF 的安装定义加载。[control-arm/control_arm/model.py:32](control-arm/control_arm/model.py#L32) · [达妙网页单臂安装](ttt/dm-motor-h7/arm_control_panel.html#L2358)

### 4.0 双目定位与双臂安装

内置双臂场景的左右相机中心位于世界 $(0.08,\pm0.06,0.78)\,\mathrm m$，朝世界 $+X$，三维外壳与相机中心使用相同的 MJCF 安装坐标。双目线程在同一个模型的独立数据区中复制每帧关节姿态和黄色感知球位置。左右图像由该状态采集，解算后的世界坐标 $\hat p_W$ 与同帧球心 $p_W$ 的差为 $e_W=\hat p_W-p_W$，视觉页显示 $\lVert e_W\rVert_2$。模型球心仅用于误差计算，发布给空间控制的是通过质量检查的视觉估计。[control-arm/control_arm/backend/upper_body.xml:27](control-arm/control_arm/backend/upper_body.xml#L27) · [control-arm/control_arm/backend/tracker/simulation.py:41](control-arm/control_arm/backend/tracker/simulation.py#L41) · [control-arm/control_arm/backend/tracker/evaluation.py:10](control-arm/control_arm/backend/tracker/evaluation.py#L10)

有效定位帧用青色框标出左右图中参与三角测量的配对目标。设左右检测分数为 $c_L,c_R\in[0,1]$，双目检测置信度取 $\min(c_L,c_R)$，默认有效定位门限为 0.30。视觉页用百分比显示三者。[control-arm/control_arm/backend/tracker/default.yaml:11](control-arm/control_arm/backend/tracker/default.yaml#L11) · [control-arm/control_arm/backend/tracker/service.py:272](control-arm/control_arm/backend/tracker/service.py#L272) · [control-arm/control_arm/pages.py:1131](control-arm/control_arm/pages.py#L1131)

Windows 下双击工程根目录的 [start_tracker.bat](start_tracker.bat#L1)，即可用 `t88` 环境打开 MuJoCo 原生三维窗口、双目画面和关节面板。启动脚本默认使用 640×480，并开启逐帧评估记录。终端持续输出 `WAIT_SELECTION` 时，视觉管线已运行，等待用户框选。跟踪器子目录也提供启动入口，两处入口均从工程根目录运行并转发额外启动参数。若终端显示 `Startup or runtime failure`，可查看同一窗口上方的原始错误与退出码。[ttt/tracker/start_tracker.bat#L2](ttt/tracker/start_tracker.bat#L2)[ttt/tracker/main.py#L112](ttt/tracker/main.py#L112) · [start_tracker.bat#L20](start_tracker.bat#L20)

[tracker 规格](ttt/tracker/project_spec.md#L1)定义左光学系右、下、前为正方向。固定头部的双相机平行布置，基线由编译后的相机位置差获得。依据实际渲染尺寸 $W,H$ 和垂直视场角 $\theta_y$，设 $f_x=f_y=H/[2\tan(\theta_y/2)]$，$(c_x,c_y)=((W-1)/2,(H-1)/2)$。左右 RGB 在同一次物理状态上渲染。已知点投影测试使用球体 RGB 轮廓的包围盒中心作像素级比较，球体的透视轮廓允许与几何中心投影存在小幅偏差。[ttt/tracker/scene.xml#L2](ttt/tracker/scene.xml#L2) · [ttt/tracker/simulation.py#L27](ttt/tracker/simulation.py#L27) · [ttt/tracker/main.py#L15](ttt/tracker/main.py#L15)

各相机独立调用 YOLO 与 ByteTrack。选框匹配按 $\mathrm{IoU}=|A\cap B|/|A\cup B|$ 排序，同分时比较中心距离，左右类别必须相同。绑定后按各自的轨迹 ID 与类别匹配。对像素中心 $\bigl(u_L,v_L\bigr),\bigl(u_R,v_R\bigr)$，先检查有限值、正视差门限、垂直残差和深度范围，再计算

$$
d=u_L-u_R,\quad Z=\frac{f_x B}{d},\quad
X=\frac{(u_L-c_x)Z}{f_x},\quad Y=\frac{(v_L-c_y)Z}{f_y},\quad
p_W=R_{W,CL}p_{CL}+t_{W,CL}.
$$

轴向深度为 $Z$，量测距离为 $\|p_{CL}\|_2$。小像素随机误差下 $\sigma_Z\approx f_xB\sigma_d/d^2$。遮挡和视角可能使左右框中心对应不同物理点，进而产生系统偏差。单侧丢失或几何拒绝时，坐标字段为 null。[ttt/tracker/service.py#L20](ttt/tracker/service.py#L20) · [ttt/tracker/triangulation.py#L5](ttt/tracker/triangulation.py#L5) · [ttt/tracker/default.yaml#L1](ttt/tracker/default.yaml#L1)

两个固定安装系相对左光心的位置分别为 $(-0.22,0.25,-0.05)$ 和 $(0.22,0.25,-0.05)\,\mathrm{m}$。绕左光学系向下的 $+Y$ 轴分别旋转 $-90^\circ$ 和 $+90^\circ$，使基座法向 $+Z_A$ 分别映射到左光学系的 $-X_{CL}$ 和 $+X_{CL}$。

$$
R_y(\theta)=
\begin{bmatrix}
\cos\theta&0&\sin\theta\\
0&1&0\\
-\sin\theta&0&\cos\theta
\end{bmatrix},
\qquad R_y(\theta)\boldsymbol e_z=(\sin\theta,0,\cos\theta)^T.
$$

世界安装位姿由 $T_{W,A}=T_{W,CL}T_{CL,A}$ 得到，其中 $R_{W,CL}=R_{W,M}\operatorname{diag}(1,-1,-1)$。MuJoCo 直接挂载两套带独立命名前缀的 arm4，复用网格、惯量、关节限位、被动阻尼及位置伺服。安装姿态会改变世界重力在各臂局部坐标中的分量 $\boldsymbol g_A=R_{W,A}^{T}\boldsymbol g_W$。[ttt/tracker/simulation.py#L14](ttt/tracker/simulation.py#L14) · [ttt/tracker/simulation.py#L43](ttt/tracker/simulation.py#L43) · [models/arm4/arm4.xml#L15](models/arm4/arm4.xml#L15)

设双臂共 $14$ 个旋转关节为 $q$。仿真求解

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau_a+\tau_{\mathrm{passive}}+J_c^T\lambda,\qquad
\tau_{a,i}=s_i\operatorname{clip}\big(k_{p,i}(q_{d,i}-q_i)-k_{v,i}\dot q_i\big).
$$

$s_i$ 为所属臂的使能状态。使能时以当前 $q_i$ 初始化 $q_{d,i}$，抑制目标跳变。禁用时驱动器力为零，重力、被动阻尼和接触继续作用。积分采用 $h=2\,\mathrm{ms}$ 的 MuJoCo `implicitfast`，在速度更新中隐式处理受支持力项的一阶速度导数。接触由原模型的软约束参数决定，默认 `solref=(0.01,1)` 和 `solimp=(0.9,0.95,0.001)`。两臂继承网格碰撞位掩码 `contype=1, conaffinity=0`。[ttt/tracker/simulation.py#L70](ttt/tracker/simulation.py#L70) · [models/arm4/arm4.xml#L54](models/arm4/arm4.xml#L54)

目标球是 MuJoCo 的 `mocap` 刚体。原生窗口通过 `viewer.sync()` 将鼠标扰动写入目标位姿，仿真推进后从同一状态采集左右 RGB，并在独立评估分支读取球心 site。释放鼠标后保持最后的位姿。[ttt/tracker/scene.xml#L20](ttt/tracker/scene.xml#L20) · [ttt/tracker/main.py#L59](ttt/tracker/main.py#L59)

场景包含带阴影的主光、无投影补光和相机头灯。新增左右对称的无投影方向光，从外侧上方照向双臂。每盏侧光的环境光为 0.02，漫反射为 0.22。环境分量提亮阴影，漫反射随 $\max(0,\boldsymbol{n}\cdot\boldsymbol{l})$ 增加，其中 $\boldsymbol{n}$ 为表面法向，$\boldsymbol{l}$ 指向光源。头灯的环境光、漫反射和镜面分量分别为 0.18、0.48、0.25。原有补光的环境光及漫反射为 0.07 和 0.28。光照同时作用于原生窗口与双目 RGB，可能改变检测置信度。[ttt/tracker/scene.xml#L3](ttt/tracker/scene.xml#L3) · [ttt/tracker/scene.xml#L11](ttt/tracker/scene.xml#L11)

球心真值由 $p_{CL,\mathrm{truth}}=R_{W,CL}^{T}(p_{W,\mathrm{truth}}-t_{W,CL})$ 转到左光学系。评估分别在左光学系和世界系计算 $e_i=p_{i,\mathrm{est}}-p_{i,\mathrm{truth}}$，轴向 MAE 为 $N^{-1}\sum_i|e_{i,j}|$，RMSE 为 $\sqrt{N^{-1}\sum_i e_{i,j}^2}$。三维统计对 $\|e_i\|_2$ 使用同一计算方法。无有效样本时统计值为 null。终端每 0.2 秒报告最新处理帧的真值、相机推理值和有符号误差，坐标以米计，误差以毫米计。状态变化时立即打印，未选中、跟踪丢失或质量门限拒绝时显示状态与缺失标记。[ttt/tracker/evaluation.py#L8](ttt/tracker/evaluation.py#L8) · [ttt/tracker/main.py#L15](ttt/tracker/main.py#L15)

操作时在左右 RGB 窗口按 **S** 冻结同一帧并依次框选，按 **P** 暂停或继续，按 **C** 清空，按 **Q** 退出。选框完成后，在 MuJoCo 三维窗口双击小球，再按住 **Ctrl** 拖动鼠标右键，同时按 **Shift** 可在水平面移动。关节面板按侧提供使能与七个角度滑块。运行依赖见 [ttt/tracker/requirements.lock.txt#L1](ttt/tracker/requirements.lock.txt#L1)，默认检测权重为本地 `ttt/tracker/models/yolo11n.pt`，来自 [Ultralytics 官方发布](https://github.com/ultralytics/assets/releases/tag/v8.3.0)。每次会话独立记录标定与估计数据，评估模式追加真值及误差统计。[ttt/tracker/ui.py#L11](ttt/tracker/ui.py#L11) · [ttt/tracker/main.py#L33](ttt/tracker/main.py#L33)

CPU 演示配置将跟踪器输入置信度设为 0.12，允许 ByteTrack 用低分框维持轨迹。定位发布要求左右轨迹的检测置信度均不低于 0.30，低分已绑定帧报告 `LOW_CONFIDENCE`。数据年龄上限为 350 ms，选框 IoU 下限为 0.30。提高发布置信度或选框 IoU 会减少误关联机会，也会增加无定位结果或选框失败。缩短年龄上限会拒绝更多延迟帧。提高视差下限 2 px 会缩短最远有效距离，收紧垂直残差上限 3 px 会提高对错配和遮挡的拒绝率。[ttt/tracker/default.yaml#L6](ttt/tracker/default.yaml#L6) · [ttt/tracker/service.py#L114](ttt/tracker/service.py#L114) · [ByteTrack 原论文](https://arxiv.org/abs/2110.06864)

#### 球体中心修正与双目轨迹重获

对半径 $r$ 的球体，归一化横坐标 $x$ 对应的竖直视平面与球体相切时，满足 $(X-Zx)^2=r^2(1+x^2)$。两条切线横坐标的中点为 $x_{\mathrm{box}}=XZ/(Z^2-r^2)$，球心投影的横坐标为 $X/Z$。右眼将 $X$ 换成 $X-B$，所以理想球体轮廓框产生

$$
d_{\mathrm{box}}=\frac{f_x B Z}{Z^2-r^2},\quad
Z_{\mathrm{box}}=Z-\frac{r^2}{Z},\quad
\frac{\partial Z}{\partial d}=-\frac{Z^2}{f_xB}.
$$

球体完整可见且检测框贴合轮廓时，左右框中心的垂直坐标一致，仍会产生上述深度偏差。默认球体类别为 49，半径为 $r=0.13\,\mathrm{m}$。在线定位对该类使用 $Z=(Z_{\mathrm{box}}+\sqrt{Z_{\mathrm{box}}^2+4r^2})/2$，输出的 `point_definition` 为 `sphere_center_from_bbox`。横向坐标继续使用 $X=(u_L-c_x)Z_{\mathrm{box}}/f_x$ 和 $Y=(v_L-c_y)Z_{\mathrm{box}}/f_y$，其中 $Z_{\mathrm{box}}$ 恰好抵消像面中心的放大因子。非匹配类别或省略 `sphere` 时采用通用框中心三角测量。球半径作为测量配置提供，仿真球心真值仍只进入评估支路。会话帧 1390–1472 的 83 个有效样本中，$Z$ 实测偏差均值为 −10.30 mm，理想球体预计 −11.25 mm。离线应用修正后，$Z$ RMSE 从 12.91 mm 降至 7.76 mm。640×480 下 $f_x=461.04$ px、$B=0.12$ m，在 $Z=1.5$ m 附近每 1 px 视差误差约对应 40.7 mm 深度变化。[ttt/tracker/default.yaml#L18](ttt/tracker/default.yaml#L18) · [ttt/tracker/triangulation.py#L5](ttt/tracker/triangulation.py#L5)

黄框标记当前相机的候选轨迹，标签依次为该侧轨迹 ID 和检测置信度，绿框对应已经绑定的同侧轨迹。丢失原 ID 时，重获保留仍可见的原绑定，从缺失侧搜索同类别框，要求左右候选通过发布置信度、正视差、垂直残差和深度范围检查。设上一有效左光学系位置为 $p_{\mathrm{last}}$，采集时间差为 $\Delta t$，候选三维位置 $p$ 须满足

$$
\|p-p_{\mathrm{last}}\|_2\leq\min(g_{\max},g_0+v_{\max}\Delta t).
$$

默认 $g_0=0.08\,\mathrm m$、$v_{\max}=1.0\,\mathrm{m/s}$、$g_{\max}=0.45\,\mathrm m$。唯一候选须连续 2 个新鲜帧保持同一左右 ID 组合，再更新两侧轨迹 ID，保留逻辑目标 ID。确认期间显示 `REACQUIRE_PENDING`，成功帧的终端显示 `REACQUIRED`。出现多组满足条件的候选时，系统报告 `PAIR_AMBIGUOUS`，等待原绑定恢复或用户按 **S** 重新框选。增大门限可覆盖更快的移动和更远的回归位置，也会增加同类目标误关联机会。提高确认帧数会拉长恢复时间。[ttt/tracker/ui.py#L51](ttt/tracker/ui.py#L51) · [ttt/tracker/service.py#L141](ttt/tracker/service.py#L141) · [ttt/tracker/default.yaml#L13](ttt/tracker/default.yaml#L13) · [ttt/tracker/evaluation.py#L26](ttt/tracker/evaluation.py#L26)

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

#### MuJoCo Playground 独立仿真验证

`mujoco_playground/` 保存官方主分支源码快照 `7c2f1c01bd30ff3be20086118ca6b4deadb0f42b`。主分支 1.1.0 要求 Python 3.12–3.14、MuJoCo 4.0+ 和 PyTorch 2.7+，见 [mujoco_playground/pyproject.toml:5](mujoco_playground/pyproject.toml#L5) 与 [mujoco_playground/pyproject.toml:20](mujoco_playground/pyproject.toml#L20)。本地验收选用兼容 Python 3.11 的 `playground 0.0.5`。隔离环境位于 `.cache/playground-t88`，继承 Anaconda t88 的 MuJoCo 3.4.0 与 NumPy，额外依赖装在隔离环境中。关键版本统一记录在 [.cache/playground-constraints.txt:1](.cache/playground-constraints.txt#L1)。

[mujoco_playground/run_cartpole_t88.bat:1](mujoco_playground/run_cartpole_t88.bat#L1) 运行兼容版自带的 `CartpoleBalance`。环境重置后在 JAX CPU 后端编译并反复执行零输入状态转移。设 $s_k$ 为仿真状态、$u_k=0$ 为执行器命令，控制步进为 $s_{k+1}=\Phi_{h}^{N}(s_k,u_k)$，其中 $N=\operatorname{round}(\Delta t_{\mathrm{ctrl}}/h)$，$h$ 是物理子步长。默认 $h=\Delta t_{\mathrm{ctrl}}=0.01\,\mathrm{s}$，一次控制步包含一个物理子步，100 步对应 1 秒。验收检查观测和奖励的有限性，覆盖环境重置、JIT 编译与物理步进。子步实现见 [.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py:155](.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py#L155)，任务配置见 [.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/dm_control_suite/cartpole.py:46](.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/dm_control_suite/cartpole.py#L46)。

固定控制周期时，缩小 `sim_dt` 并保持 `ctrl_dt/sim_dt` 为整数可增加物理子步数，提高时间分辨率，同时增加开销。增大 `ctrl_dt` 会减慢动作更新。示例采用上游默认值。主工程 arm4 的 `implicitfast` 步长为 0.002 秒，见 [models/arm4/arm4.xml:54](models/arm4/arm4.xml#L54)。

本地 CPU 验收中，`CartpoleBalance` 完成 100 步，末步观测维度为 5，奖励约为 0.53894。原 t88 环境加载 arm4 完成 100 步，7 个关节的位置均为有限值，仿真时间达到 0.2 秒。兼容版导入所需的 Menagerie 模型资源使用上游固定提交 `14ceccf557cc47240202f2354d684eca58ff8de4`，已部署在隔离环境的 `external_deps` 中，见 [.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py:34](.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py#L34)。

`PandaPickCube` 也通过 CPU 仿真验收。默认控制周期 0.020 秒，物理子步长 0.005 秒，每个控制周期包含 4 个子步。零输入执行 10 个控制周期后，观测和奖励均为有限值。此验收覆盖抓取场景的模型加载与接触场景步进。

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

### 独立标定的关节映射与限幅

菜单 **7** 在静止的同一反馈帧采集电机参考角 $m_0$，并配对人工摆放的模型角 $q_0$。以度计算

$$
q=q_0+\frac{m-m_0}{sr},\qquad m=m_0+sr(q-q_0),\qquad s\in\{-1,+1\},\quad r>0.
$$

将电机上下限 $m_-,m_+$ 分别代入并排序得到区间 $[q_-,q_+]$。匹配同一设备与电机 ID、人工通过映射验证并填入模型侧安全余量 $\delta$ 后，计算 $[q_-+\delta,q_+-\delta]\cap[q_{\mathrm{MJCF,min}},q_{\mathrm{MJCF,max}}]$。仅保存包含 $q_0$ 且宽度大于零的有效输出范围。该公式适用于连续角度与线性独立传动。验证视图直接用换算后的角度更新正向运动学，超模型限位时如实显示并提示。[control2/pose_calibration.py:37](control2/pose_calibration.py#L37) · [control2/pose_calibration.py:208](control2/pose_calibration.py#L208)

Control2 目标以模型度提交，转换为弧度交给五次规划。快速输入只保留各轴最新目标。每轴首次设角前，目标显示跟随实测且不进入位置指令。首次规划从该轴实测状态起步，已有指令的轴从上一参考的 $(q,\dot q,\ddot q)$ 接续。按传动倍率 $r$ 约束模型速度和加速度，分别取 $\min(0.35,1.5/r)$ rad/s 与 $\min(0.75,3.5/r)$ rad/s²。规划使用已验证标定交集与板端 Flash 软限位，发送前将模型参考换算为电机度。反馈姿态经逆映射只用于实测显示及控制检查。[control2/joint_control.py:279](control2/joint_control.py#L279) · [control-arm/control_arm/trajectory.py:63](control-arm/control_arm/trajectory.py#L63)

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

#### Control Arm 工作台 PSO 点位和位姿

双臂跟踪迁自 `ttt`。求解以当前实测或仿真关节角 $q_0$ 为起点，由独立 MuJoCo 状态计算完整场景的 FK。位置任务以 $e=p^*-p_T$ 和平移雅可比做 4 步阻尼最小二乘暖启动，$\Delta q=J^\top(JJ^\top+0.025^2I)^{-1}e$，每轴增量先裁剪至 ±0.20 rad，再乘自适应增益。位姿任务把旋转向量和角雅可比乘 0.15 m/rad 后叠加到方程。种群保留 $q_0$ 与暖启动解，围绕暖启动做标准差 $0.065g$ rad 的局部高斯采样，其中 $g$ 是步长增益。每第 10 次重试将一半粒子用于限位内均匀探索。惯性权重从 0.9 向 0.4 线性递减，认知和社会系数均为 2。粒子搜索步长上限是关节行程的 20% 乘 $g$，候选角始终在有效限位内。[ttt/dual_arm_control.py:124](ttt/dual_arm_control.py#L124) · [control-arm/control_arm/backend/dual_arm_control.py:79](control-arm/control_arm/backend/dual_arm_control.py#L79) · [control-arm/control_arm/backend/trajectory_controller.py:120](control-arm/control_arm/backend/trajectory_controller.py#L120)

适应度按 $d=\|p_T-p^*\|$、$s=\min(d/0.008,1)$ 连续定义。$\theta$ 是 SO(3) 角误差，位置任务取零。

$$
d-0.010e^{-d^2/(2\cdot0.020^2)}
-0.006e^{-d^2/(2\cdot0.008^2)}
-0.004(1-3s^2+2s^3)+0.006\|q-q_0\|+0.12\theta .
$$

线性远场、20/8 mm 高斯和 8 mm 内的终端势阱保留来自 `ttt` 的连续定义。误差高于 2 mm 且改善不足 0.2 mm，或连续关节增量内积小于 $-10^{-4}\,\mathrm{rad}^2$，都计为一次平台或震荡，累计连续五轮后 `AdaptiveLRScheduler` 将增益乘 0.7，最低 0.35，并记录触发原因。首次观测按实际可用轴数记录关节增量。目标较上次提交移动超过 10 mm 或姿态目标变化时重置调度器。搜索目标为 2 mm，候选通过位置门限与可选姿态 5° 检查后进入五次规划及场景碰撞检查。[control-arm/control_arm/backend/dual_arm_control.py:137](control-arm/control_arm/backend/dual_arm_control.py#L137)

拖动期间，每臂合并最新目标并最多保留一个后台请求，通常每 0.12 s 派发一轮。新解到达时用当前场景和最新目标复核 FK。同一目标换版后，只有请求年龄不超过 0.32 s、目标位置变化不超过 30 mm、可选姿态变化不超过 10° 时，才允许复核其候选，必要时对最新目标做一轮四步阻尼修正。通过同一套位置和姿态接受门限后，从当前参考 $q,\dot q,\ddot q$ 接续五次轨迹。后台求解或替换轨迹被拒绝时，继续当前已验证轨迹及碰撞监测。0.08 rad/s 的起步速度条件用于首次运动。[control-arm/control_arm/spatial.py:172](control-arm/control_arm/spatial.py#L172) · [control-arm/control_arm/runtime.py:852](control-arm/control_arm/runtime.py#L852)

从当前 TCP 向上追溯参与求解的旋转关节。取根部 $c$ 为首轴上最靠近第二轴的点，单轴链取首轴锚点。在每条铰链轴上选固定偏移点 $h_i$，其中 $h_1=c$。相邻轴上两点间距离与关节角无关。将这些距离和末轴到 TCP 的距离相加，得到根部到 TCP 最大距离的外界 $R=\sum_i\lVert h_{i+1}-h_i\rVert$，末点为 TCP。用加权最小二乘收紧 $R$，内置双臂夹爪尖端约为 0.6261 m。链不满足条件时维持基础门限。

$$
\Delta=\max(0,\lVert p^*-c\rVert-R),\qquad
d_{\rm accept}=0.008\,\mathrm m+\Delta,\qquad
d_{\rm settle}=0.010\,\mathrm m+\Delta.
$$

PSO 继续用原目标 $p^*$ 算残差和显示目标球，径向超出量 $\Delta$ 只放宽位置接受与到达门限。实际到达还要求可选姿态误差不超过 5°、关节速度不超过 0.07 rad/s 并驻留 0.25 s。超范围时显示稳定跟踪状态及原始误差。[control-arm/control_arm/spatial.py:46](control-arm/control_arm/spatial.py#L46) · [control-arm/control_arm/runtime.py:952](control-arm/control_arm/runtime.py#L952)

视口目标球默认用 MuJoCo 原生透视操纵。指定世界轴或平面时，令 $o$ 为相机位置、$f$ 为相机前向、$a$ 为按下时的球心，令 $d(u)$ 为由视口实际图像区域和相机视锥得到的像素射线。取 $P(u)=o+d(u)\frac{(a-o)\cdot f}{d(u)\cdot f}$，也就是像素射线在固定相机深度上的点。将 $P(u)-P(u_0)$ 投影到所选世界轴后加到 $a$，拖动幅度随透视深度变化，平面近乎侧对相机时也保持有限。[control-arm/control_arm/viewport.py:370](control-arm/control_arm/viewport.py#L370)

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

##
### SolidWorks final 装配体与夹爪开合轴

八轴场景入口为 [models/arm4/scene_final_gripper.xml#L1](models/arm4/scene_final_gripper.xml#L1)，可经 `DynamicsSimulator(scene_path=...)` 加载。七轴训练和既有七维控制器使用 [models/arm4/scene_final.xml#L1](models/arm4/scene_final.xml#L1)，夹爪随 J7 刚性运动。两者保留 `joint7` 为原控制接口的末端参考，`gripper_reference` 为夹爪安装参考。Viewer 的站点组 3 显示红、绿、蓝 XYZ，组 4 显示橙色转轴。[ttt/dynamics_simulator.py#L34](ttt/dynamics_simulator.py#L34) [models/arm4/arm4_final_gripper.xml#L113](models/arm4/arm4_final_gripper.xml#L113)

SolidWorks COM 读取顶层与嵌套子装配。从 141 个可三角化实例选取 25 个结构件、电机主要部件和两片夹爪，省略紧固件和内部细节。CAD 三角顶点采用 mm，组件平移与配合点采用 m。设 $p_0$ 为 CAD 底座安装中心，$R_{WS}$ 将 CAD 的 $-Y$ 旋转至仿真的 $+Z$，则网格与关节先转换至仿真世界，再写入刚体局部坐标：

$$
x_W=R_{WS}(R_{SC}(10^{-3}x_C)+t_{SC}-p_0)+[0,0,0.35]^\top,
\qquad x_i=R_i^\top(x_W-p_i).
$$

父子变换为 $R_{i-1}^\top R_i$ 和 $R_{i-1}^\top(p_i-p_{i-1})$。CAD 当前构型为仿真零位。J1–J7 的局部 $+Z$ 沿选定配合轴，局部 $X/Y$ 由正交基补齐。J2 的轴上原点投影至 Coincident30 贴合面。J4 取 Coincident42 的中心点和法向。J8 取夹爪子装配的 Concentric1 轴与 Coincident1 贴合面的交点，沿子装配 $+Z$ 定义正转。实机编码器零点、正方向和机械行程待标定。

| 轴 | 依据 | MJCF |
| --- | --- | --- |
| J1 | Concentric78 | [models/arm4/arm4_final_gripper.xml#L46](models/arm4/arm4_final_gripper.xml#L46) |
| J2 | Concentric91 与 Coincident30 | [models/arm4/arm4_final_gripper.xml#L56](models/arm4/arm4_final_gripper.xml#L56) |
| J3 | Concentric100 | [models/arm4/arm4_final_gripper.xml#L67](models/arm4/arm4_final_gripper.xml#L67) |
| J4 | Coincident42 | [models/arm4/arm4_final_gripper.xml#L77](models/arm4/arm4_final_gripper.xml#L77) |
| J5 | Concentric84 | [models/arm4/arm4_final_gripper.xml#L87](models/arm4/arm4_final_gripper.xml#L87) |
| J6 | Concentric87 | [models/arm4/arm4_final_gripper.xml#L98](models/arm4/arm4_final_gripper.xml#L98) |
| J7 | Concentric97 | [models/arm4/arm4_final_gripper.xml#L108](models/arm4/arm4_final_gripper.xml#L108) |
| J8 | 夹爪 Concentric1 与 Coincident1 | [models/arm4/arm4_final_gripper.xml#L115](models/arm4/arm4_final_gripper.xml#L115) |

每节以旧版质量为基准，按零件凸包体积 $V_k$ 分配质量 $m_k=m_iV_k/\sum_j V_j$。质心 $c_i=\sum_k m_kc_k/m_i$，惯量按 $I_i=\sum_k[I_k+m_k(\|d_k\|^2E-d_kd_k^\top)]$ 合成，$d_k=c_k-c_i$。八轴版本将活动爪的估算质量从 J7 分给 J8。网格用于显示，碰撞掩码关闭。惯量、夹持力与机械限位需要实机数据标定。转动轴对爪上点 $x$ 的线速度雅可比为 $J_{v,i}=a_i\times(x-p_i)$，角速度列为 $J_{\omega,i}=a_i$。

仿真采用 $M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau_{\rm servo}+\tau_{\rm passive}$，目标位置伺服为 $\tau_{\rm servo}=K_p(q_{\rm cmd}-q)-K_v\dot q$。步长 2 ms，`implicitfast` 对选定速度项做隐式线性化。J8 基准行程为 $\pm15^\circ$，仿真扭矩上限为 $2~\mathrm{N\,m}$，$K_p=2~\mathrm{N\,m/rad}$、$K_v=0.12~\mathrm{N\,m\,s/rad}$。增大刚度可减小位置误差并提高振荡风险，增大阻尼可减少超调并减慢响应。行程以仿真起始范围设定，实机应以机械止挡测量值校准。[models/arm4/arm4_final_gripper.xml#L129](models/arm4/arm4_final_gripper.xml#L129) [models/arm4/arm4_final_gripper.xml#L142](models/arm4/arm4_final_gripper.xml#L142)

MuJoCo 3.4.0 已载入两种场景，各完成 2000 步正弦驱动及逐轴 0.1 rad 轴心、轴向与显示标记检查。模型资产遵循 Git 现行本地资产忽略规则。

### PPO 点位到达诊断与消融

双击 [ttt/PPO/train_ppo.bat#L8](ttt/PPO/train_ppo.bat#L8) 可选择训练模式。选项 1 沿用标准训练并尝试续训，选项 2 从零训练局部 30–50 mm 目标的负距离基线，结束后对每个固定目标集评估 50 回合。重复选择选项 2 会从头训练，并使用同一默认种子的输出目录。

调整前最新日志的 184 个回合均处于阶段 2，终点误差中位数 119.53 mm，滚动成功率最高 5%。这些是训练采样统计。固定种子的独立评估可区分策略表现与训练时的探索噪声。

令 $d=\|g-x\|_2$。目标条件策略观测目标及相对误差，动作经环境限幅后生成关节参考增量 $\Delta q_{\rm ref}=0.05\operatorname{clip}(a,-1,1)$，局部有 $\Delta x\simeq J(q)\Delta q$。局部组以标称末端为中心，在下半空间采样 30–50 mm 偏移。阶段 2 固定使用前方 ±60°、径向 200–400 mm、高度 400–800 mm 的分布。该分布尚未通过 IK 和相同伺服筛选可达性。[ttt/PPO/arm_env.py#L245](ttt/PPO/arm_env.py#L245)

原奖励包含连续距离项
$$
-1.5d+3e^{-d^2/(2\cdot0.08^2)}+6e^{-d^2/(2\cdot0.035^2)}
$$
以及逐步阶梯奖、动作与制动惩罚和终止奖。正的逐步奖励和提前终止可能产生边界外驻留收益。基线组使用 $r=-d/0.10$，保留相同终止和截断规则。训练成功率按真正终止统计，默认课程使用 20 回合窗口，仅在成功率超过 60% 或 75% 时晋级。固定分布的实验禁止晋级。[ttt/PPO/arm_env.py#L74](ttt/PPO/arm_env.py#L74) · [ttt/PPO/arm_env.py#L407](ttt/PPO/arm_env.py#L407) · [ttt/PPO/train.py#L441](ttt/PPO/train.py#L441)

令 $b_t$ 表示回合边界。外部超时时 $U_t=V(s_{t+1}^{\mathrm{final}})$，其余转移 $U_t=0$。优势与价值目标按下式计算：
$$
\delta_t=r_t+\gamma[(1-b_t)V(s_{t+1})+U_t]-V(s_t),\qquad
\hat A_t=\delta_t+\gamma\lambda(1-b_t)\hat A_{t+1},\qquad
\hat R_t=V(s_t)+\hat A_t.
$$
真实终止无 bootstrap，外部超时使用重置前末状态的价值且切断跨回合递推。PPO 的概率比 $\exp(\log\pi_\theta(a_t|s_t)-\log\pi_{\mathrm{old}}(a_t|s_t))$ 针对同一个原始高斯样本，物理动作由环境限幅。[ttt/PPO/ppo_agent.py#L132](ttt/PPO/ppo_agent.py#L132) · [ttt/PPO/ppo_agent.py#L208](ttt/PPO/ppo_agent.py#L208) · [ttt/PPO/train.py#L412](ttt/PPO/train.py#L412)

四组实验采用两档采样与两种奖励的全组合，并按采样、奖励及种子隔离日志和检查点。各组用相同种子集合与训练预算，从头训练。评估用确定性动作和相同的局部、阶段 2 目标集，输出按初始距离分桶的成功率、最小和终点误差中位数、终点误差 P90。[ttt/PPO/train.py#L169](ttt/PPO/train.py#L169) · [ttt/PPO/train.py#L591](ttt/PPO/train.py#L591)

参考 [FetchReach](https://robotics.farama.org/envs/fetch/reach/)、[多目标机器人基准](https://arxiv.org/abs/1802.09464)、[HER](https://arxiv.org/abs/1707.01495) 与 [CleanRL](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py)。

#### PPO 看板损失的解释

价值损失为 $L_V=\tfrac12\operatorname{mean}[(V_\theta(s_t)-\hat R_t)^2]$，其中 $\hat R_t=V_{old}(s_t)+\hat A_t^{GAE}$。价值头预测折扣回报，故 $\sqrt{2L_V}$ 对应回报单位下的均方根误差。奖励尺度、课程切换与采样策略都会改变拟合目标。不同奖励配置的原始价值损失不能直接比较。[ttt/PPO/ppo_agent.py#L440](ttt/PPO/ppo_agent.py#L440)

设 $\rho_t=\exp(\log\pi_\theta(a_t|s_t)-\log\pi_{old}(a_t|s_t))$，$\tilde A_t$ 为本轮归一化优势，则 $L_\pi=-\operatorname{mean}[\min(\rho_t\tilde A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\tilde A_t)]$。更新前 $\rho_t\approx1$ 且整批 $\tilde A_t$ 均值近零，策略损失自然接近零。小幅负值可反映当批代理目标改善。跨轮次数据变化，策略损失的绝对大小无法衡量任务水平。总损失为 $L_\pi+c_vL_V-c_eH$，看板分别记录各小批次及各更新轮次分项的均值。[ttt/PPO/ppo_agent.py#L414](ttt/PPO/ppo_agent.py#L414) · [ttt/PPO/ppo_agent.py#L432](ttt/PPO/ppo_agent.py#L432)

损失用于定位优化问题，任务表现按固定目标的驻留成功率、最小误差、终点误差和 P90 衡量。策略损失接近零且任务长期停滞时，可进一步测 KL、裁剪比例和学习率。价值损失持续升高时，按相同奖励和课程条件对照回报尺度及解释方差 $1-\operatorname{Var}(\hat R-V)/\operatorname{Var}(\hat R)$，回报方差近零时该指标不稳定。

##### 折扣回报、价值监督与 GAE

状态 $s_t$ 在动作前观测，策略采样 $a_t$，仿真返回奖励 $r_t$ 和下一状态。自然终止前的实际折扣回报为 $G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}$。奖励来自每个状态转移，未来动作由策略闭环采样。Critic 给出标量 $V^\pi(s_t)=\mathbb E_\pi[G_t\mid s_t]$，期望包含当前动作和后续动作。条件于当前选定动作的值是 $Q^\pi(s_t,a_t)=\mathbb E_\pi[G_t\mid s_t,a_t]$。优势 $A^\pi=Q^\pi-V^\pi$ 比较该动作与当前策略在同一状态的平均表现。项目在一份 rollout 中以旧 Critic 和实际奖励估计优势，使用 $V_{old}(s_t)+\hat A_t$ 作固定回归目标，用 $L_V=\tfrac12\operatorname{mean}[(V_\theta-\hat R)^2]$ 拟合。系数 $1/2$ 不改变损失的最优点，抵消平方求导的系数 2。[ttt/PPO/ppo_agent.py#L122](ttt/PPO/ppo_agent.py#L122) · [ttt/PPO/ppo_agent.py#L441](ttt/PPO/ppo_agent.py#L441)

GAE（广义优势估计）用 $(\gamma\lambda)^k$ 加权累计同一回合的 TD 残差。$\lambda=0$ 只用一步残差，通常方差较小而更依赖价值网络；$\lambda=1$ 使用完整片段的残差，相邻价值项抵消，未真实终止时仍保留片段边界的价值估计。真实成功终止后的价值为零，外部超时使用重置前末状态估计且不串到下一回合。Actor 使用归一化后的优势，正值倾向于提高当时样本动作的概率，负值倾向于压低，PPO 裁剪限制更新收益。[ttt/PPO/ppo_agent.py#L208](ttt/PPO/ppo_agent.py#L208) · [ttt/PPO/ppo_agent.py#L415](ttt/PPO/ppo_agent.py#L415)

#### 冻结 PPO 策略的终点距离分布

对局部负距离组默认种子的最新检查点，在 CPU 无头 arm4 环境中使用确定性动作，按种子 30000–30199 分别评估 200 个局部目标和 200 个阶段 2 目标。每个回合在成功终止或到达 200 步上限时取末端距离。局部组驻留成功率 100%，均值 10.01 mm，样本标准差 2.94 mm，中位数 11.29 mm，P90 12.77 mm，偏度 −0.87，Shapiro–Wilk $W=0.8867$，$p=3.86\times10^{-11}$。阶段 2 组驻留成功率 0%，均值 158.47 mm，样本标准差 58.62 mm，中位数 158.46 mm，P90 234.72 mm，偏度 0.43，$W=0.9821$，$p=0.0121$。两个采样分布分别在 5% 水平拒绝正态假设，结果针对本次冻结权重与重置分布。[ttt/PPO/train.py#L169](ttt/PPO/train.py#L169)

距离 $d=\|e\|_2$，其中 $e=g-x$。即使误差向量服从零均值各向同性高斯 $e\sim\mathcal N(0,\sigma^2 I_3)$，也有 $d/\sigma\sim\chi_3$，而 $d^2/\sigma^2\sim\chi^2_3$。PPO 的探索高斯属于关节动作采样分布。确定性评估走 Actor 均值，再经闭环非线性动力学及成功或超时停止规则得到距离。局部组按 15 mm 驻留条件提前停止，终点距离的统计会受停止规则影响。如需测稳态误差，应另用统一时刻或固定驻留窗口，并区分目标分布。[ttt/PPO/ppo_agent.py#L147](ttt/PPO/ppo_agent.py#L147) · [ttt/PPO/arm_env.py#L384](ttt/PPO/arm_env.py#L384)

##### 单一固定目标的重复性

沿用局部负距离组最新检查点，同一目标坐标 $g=(-0.390252,-39.700174,909.260220)$ mm（世界坐标），每回合使用同一初始姿态、重置种子 30000 和确定性动作。200 次均在第 84 步成功终止，初始距离 38.405828 mm，最小与终点距离均为 10.427087 mm。终点距离仅有一个观测值，极差和样本标准差均为零。该结果在数值上表现为单点退化分布，常规正态性检验没有可辨识的方差。[ttt/PPO/arm_env.py#L315](ttt/PPO/arm_env.py#L315) · [ttt/PPO/ppo_agent.py#L147](ttt/PPO/ppo_agent.py#L147)

##### 训练首个目标的重复性

从局部负距离组 144290 步检查点读取训练种子 0，按训练入口首次重置逻辑重建首个训练目标，世界坐标为 $(11.726928,-35.017288,915.829176)$ mm，初始距离 30.745599 mm。冻结网络并以确定性动作在相同初始姿态上重复 200 次，全部于第 63 步成功，终点距离始终为 11.929050 mm，标准差为零，呈单点分布。[ttt/PPO/train.py#L389](ttt/PPO/train.py#L389) · [ttt/PPO/ppo_agent.py#L147](ttt/PPO/ppo_agent.py#L147)

##### 训练首点与训练式动作采样

保持 144290 步权重、训练首点、初始姿态和终止规则固定，使用训练路径从高斯策略逐步采样动作，由环境执行限幅。PyTorch 动作随机流以 30000 初始化一次，各回合继续使用该随机流。200 条实际仿真距离存于 [逐回合数据](ttt/PPO/logs/local_distance_seed0/fixed_training_goal_distances_step144290.csv)。196 次成功，4 次超时。全部终点距离均值 9.716 mm，样本标准差 6.406 mm，范围 1.505–51.713 mm，Shapiro–Wilk $W=0.5452$，$p=1.46\times10^{-22}$；成功样本均值 8.909 mm，样本标准差 2.988 mm，$W=0.9703$，$p=0.000363$。两者均拒绝正态。4 个超时距离为 43.076–51.713 mm，构成右侧长尾。成功组距离受 15 mm 停止条件约束。与冻结均值动作测试的零方差不同，本测试的随机性来自动作采样及其对闭环轨迹和停止时刻的影响。[ttt/PPO/ppo_agent.py#L132](ttt/PPO/ppo_agent.py#L132) · [ttt/PPO/train.py#L408](ttt/PPO/train.py#L408) · [ttt/PPO/arm_env.py#L384](ttt/PPO/arm_env.py#L384)

##### 终点距离区间概率图

[ttt/PPO/plot_distance_distribution.py#L50](ttt/PPO/plot_distance_distribution.py#L50) 读取 PPO 固定训练点评估 CSV 的 `final_mm`。默认组宽 $h=0.1\,\mathrm{mm}$，分组为 $[ih,(i+1)h)$。实测百分比为 $100n_i/N$，其中 $n_i=\sum_{j=1}^{N}\mathbf{1}\{ih\le d_j<(i+1)h\}$，$d_j$ 为第 $j$ 回合的末端距离。200 回合中每个样本贡献 0.5 个百分点。正态对照采用最大似然参数 $\hat\mu=N^{-1}\sum_j d_j$ 和 $\hat\sigma^2=N^{-1}\sum_j(d_j-\hat\mu)^2$。拟合线在各组中点连接区间概率 $100[F((i+1)h)-F(ih)]$，$F$ 为拟合正态累积分布函数。正态模型在绘图区间之外也可能有概率质量。PNG 对照实测柱与拟合线，CSV 保留全部区间的边界、计数及两种百分比。脚本默认读取最新固定点评估 CSV，PNG 与配套概率表默认输出到 `ttt/PPO/结果测试分析`，首次运行自动创建该目录。

[ttt/PPO/plot_distance_distribution.py#L94](ttt/PPO/plot_distance_distribution.py#L94) 支持指定其他 CSV、通过 `--column` 选择距离列、通过 `--input-unit` 指定原始单位（um、mm、cm、m），并通过 `--bin-width-mm` 设置换算为毫米后的组宽。图和分组表始终使用毫米。

## 5. 零力示教与全重力补偿控制 (Zero-G Compliance)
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



#### 4.7.4 PPO 奖励分解与动作平滑实验

策略动作 $a_t$ 先裁剪至 $[-1,1]^7$，位置伺服目标为 $q_{\mathrm{cmd}}=\mathrm{clip}(q+0.05a_t,q_{\min},q_{\max})$，随后推进 MuJoCo 子步。$d=\|p^*-p\|_2$ 为末端位置误差，$u=\dot q/(2\,\mathrm{rad/s})$ 为无量纲速度。限位归一化 $z=2(q-q_{\min})/(q_{\max}-q_{\min}+10^{-8})-1$ 沿用原环境对 MuJoCo 关节位置数组视图的读取时机。[ttt/PPO/arm_env.py:340](ttt/PPO/arm_env.py#L340)

十个分量求和为单步总奖励。连续距离引导和近场制动定义如下。[ttt/PPO/arm_env.py:74](ttt/PPO/arm_env.py#L74)

$$
\begin{aligned}
r_{\rm dist}&=-1.5d+3e^{-d^2/[2(0.08)^2]}, &
r_{\rm well}&=6e^{-d^2/[2(0.035)^2]},\\
r_{\rm brake}&=-0.25\max(0,1-d/0.08)\|u\|_2^2, &
r_{\rm bands}&=2\mathbf{1}_{d<0.040}+3\mathbf{1}_{d<0.025}+5\mathbf{1}_{d<0.015}+10\mathbf{1}_{d<0.010}.
\end{aligned}
$$

$$
\begin{aligned}
r_{\Delta a}&=-c_\Delta\|a_t-a_{t-1}\|_2^2, &
r_{\dot q}&=-0.05\|u\|_2^2,\\
r_a&=-0.01\|a_t\|_2^2, &
r_{\rm limit}&=-0.8\|\max(0,|z|-0.92)\|_2^2.
\end{aligned}
$$

位姿模式使用四元数双覆盖下的最短角差 $\theta=2\arccos(|\mathrm{clip}(\langle Q,Q^*\rangle,-1,1)|)$，奖励为 $r_{\rm ori}=-1.5\theta+2e^{-\theta^2/[2(0.2)^2]}$，纯位置模式设为零。稳定计数 $s$ 在 $d<0.015$ 且 $\|\dot q\|_2<0.5\,\mathrm{rad/s}$ 时加一，在距离带内速度未达标时更新为 $\max(0,s-1)$，离开距离带时清零。$r_{\rm terminal}=30\mathbf{1}_{s\ge 8}$，超时截断独立计算。$\Delta a$ 在覆盖上一步动作之前计算，回合首步以零动作作为历史参考。[ttt/PPO/arm_env.py:368](ttt/PPO/arm_env.py#L368)

$c_\Delta$ 的训练参数为 `--delta_coef`，默认 0.20，候选 0.50，实际取值随检查点保存。TensorBoard 的 `RewardTerms/*` 记录各已结束回合的分项均值，`Rollout/Episode_Reward` 记录累计回报。提高系数会增加指令突变的代价，可能降低近场动作差分，也可能拖慢收敛到目标。动作幅值描述指令大小，归一化速度描述关节实际运动，执行器机械功率需结合力矩与速度 $P=\tau^\top\dot q$ 计算。[ttt/PPO/train.py:507](ttt/PPO/train.py#L507) [ttt/PPO/train.py:310](ttt/PPO/train.py#L310) [ttt/PPO/train.py:407](ttt/PPO/train.py#L407)

A/B 评估采用同训练预算和配对种子，固定独立测试初态、目标和近场窗口，比较终止成功率、终点误差、到达时间、近场覆盖率、动作差分 RMS 及实际关节速度曲线。RMS 为 $\sqrt{\sum_{t\in W}\|a_t-a_{t-1}\|_2^2/(7|W|)}$，其中 $W$ 为满足统一近场判据的步集合。


#### 4.7.5 PPO 真机部署与 USART1 协议

闭环路径为 **达妙电机反馈 → STM32H723 → USART1 → PC 观测与 ONNX Actor → USART1 批量位置目标 → STM32H723 双 FDCAN → 电机 MIT 阻抗内环**。训练留在 MuJoCo，真机先使用确定性 Actor 做推理。USART1 为 PA9 TX、PA10 RX，921600、8N1、无流控。使用与板端电平兼容的 USB–TTL 串口，交叉连接 TX/RX 和共地，板端与上位机之间保持单一串口控制端。[ttt/dm-motor-h7/Core/Src/usart.c:41](ttt/dm-motor-h7/Core/Src/usart.c#L41) [ttt/PPO/export_onnx.py:33](ttt/PPO/export_onnx.py#L33)

串口帧为 `AA 55 CMD LEN DATA XOR`，LEN 仅计算载荷字节，XOR 为 CMD、LEN 与全部 DATA 的逐字节异或。实际状态结构以发送函数为准。[ttt/dm-motor-h7/main.c:181](ttt/dm-motor-h7/main.c#L181) [ttt/dm-motor-h7/main.c:209](ttt/dm-motor-h7/main.c#L209)

| CMD | 方向 | 内容 |
|---|---|---|
| `F0 / F1` | 请求 / 回复 | 空载荷，测试帧分别为 `AA 55 F0 00 F0` 与 `AA 55 F1 00 F1` |
| `30 / 81` | 请求 / 回复 | 请求空载荷。回复 LEN=`69`（105 字节），按 J1–J7 依序包含 7 个 15 字节记录，每轴为 `<BfffBB`，依次为状态、位置 °、速度 rad/s、力矩 N·m、MOS 温度、线圈温度 |
| `14` | PC → MCU | LEN=`1C`，按 J1–J7 打包 `<7f`，单位 °，共 33 字节含帧头与校验 |
| `82` | MCU → PC | 两字节载荷 `[原命令, 结果]`，0 成功、1 错误。批量位置 ACK 表示接受命令，固件只更新已使能轴 |
| `04` | PC → MCU | 空载荷，软件失能请求。物理急停与重力轴失能后的支撑要独立验证 |

**角度目标与 MIT 参数的分工。** 启动器的联通检查仅发送 `0xF0` 和 `0x30`。上位机显式调用位置接口时，每帧 `0x14` 发送同一时刻的七个绝对电机目标角度，不附带时间戳、轨迹系数、期望速度、刚度、阻尼或前馈力矩。如果接入 PSO 五次轨迹，发送的是按上位机节拍逐帧取样并映射到电机坐标的角度向量。STM32 将接收到的角度转为弧度，经参考速度和加速度限幅后，在 2 ms 控制周期内经 FDCAN 发送 MIT 五元组 $(p_{ref},v_{ref},K_p,K_d,0)$。固件另有 `0x11` 单轴 MIT 全参数命令，其处理函数直接发送一帧，不修改周期控制所使用的参考量与增益，后续周期仍会发送正常的 MIT 控制帧。[ttt/dm_motor_serial/__main__.py:30](ttt/dm_motor_serial/__main__.py#L30) [ttt/dm_motor_serial/__init__.py:139](ttt/dm_motor_serial/__init__.py#L139) [ttt/dm-motor-h7/main.c:532](ttt/dm-motor-h7/main.c#L532) [ttt/dm-motor-h7/main.c:639](ttt/dm-motor-h7/main.c#L639)

接收端应按长度和异或校验从字节流拆帧，允许分片和粘包。固件定时上报周期 50 ms，另支持主动查询，回复与主动上报使用同一个 `81` 帧型，当前载荷没有序列号或各轴采样时间戳。固件只保留一个待处理命令槽，建议串行调度请求和位置命令，避免连续突发写入。按 8N1 计算，一次查询、状态、位置命令及 ACK 共 $5+110+33+7=155$ 字节，净线时约 $1.68$ ms，实际控制延迟还包含 USB、系统调度和 CAN 数据年龄。[ttt/dm-motor-h7/main.c:411](ttt/dm-motor-h7/main.c#L411) [ttt/dm-motor-h7/main.c:492](ttt/dm-motor-h7/main.c#L492) [ttt/dm-motor-h7/main.c:596](ttt/dm-motor-h7/main.c#L596) [ttt/dm-motor-h7/main.c:730](ttt/dm-motor-h7/main.c#L730)

先逐轴校准并记录顺序、零位、方向和传动比。定义 $N_i>0$ 为串口反馈坐标每单位模型关节角的倍率，$s_i\in\{-1,1\}$ 为方向，$b_i$ 为模型零位对应的反馈角。模型坐标为 $q_i=s_i(\operatorname{rad}(p_i)-b_i)/N_i$、$\dot q_i=s_i v_i/N_i$。发送时采用逆映射 $p_{i,\rm cmd}=\operatorname{deg}(b_i+s_i N_iq_{i,\rm cmd})$。使用标定后的 $q$ 在 arm4 上做 FK 得到训练所用末端点位，目标也转换到同一模型基座坐标系。纯位置 Actor 的 float32 观测依次为 $[q_{norm},\dot q_{norm},p_{ee},p^*,p^*-p_{ee},d,a_{t-1}]$，共 31 维。位姿 Actor 在历史动作前插入四元数与角误差。位置归一化采用训练配置，速度采用 $\operatorname{clip}(\dot q/2,-1,1)$。[ttt/PPO/arm_env.py:265](ttt/PPO/arm_env.py#L265)

MuJoCo 的 $10\times2$ ms 子步对应 50 Hz 策略。真机内环为 2 ms，默认参考速度上限 1.5 rad/s、加速度上限 3.5 rad/s²。固件先对参考速度和加速度限幅，再积分得到 $q_r$，以 $\tau=K_p(q_r-q)+K_d(\dot q_r-\dot q)$ 跟踪。默认 $K_p=3.0$、$K_d=0.35$，因此应使用实测动作响应在仿真复现参考整形、延迟、摩擦、负载与伺服差异。直接使用 50 ms 推送对应 20 Hz，若采用这个频率，应匹配仿真决策周期并重新评估策略。若保持 50 Hz，需验证主动反馈节拍和每轴数据年龄。[models/arm4/arm4.xml:54](models/arm4/arm4.xml#L54) [ttt/dm-motor-h7/main.c:100](ttt/dm-motor-h7/main.c#L100) [ttt/dm-motor-h7/main.c:639](ttt/dm-motor-h7/main.c#L639)

验证顺序为串口 Ping → 状态解包 → 逐轴零位和符号标定 → 只读影子推理 → 单轴小幅点动 → 七轴受限闭环。上电闭环前，固件侧应能识别每轴 CAN 反馈超时与上位机命令超时，执行事先验证的安全状态，并对非有限值、机械限位和工作区异常独立保护。当前固件记录 CAN 反馈时间并执行温度保护，状态报文没有每轴新鲜度，现有主循环中未发现上位机指令超时处置。串口 ACK 和软件失能均需与实际状态和独立急停验证配合。[ttt/dm-motor-h7/main.c:349](ttt/dm-motor-h7/main.c#L349) [ttt/dm-motor-h7/main.c:625](ttt/dm-motor-h7/main.c#L625)


上位机可以导入 `ttt.dm_motor_serial.DmMotorSerial`。用 `ping`、`request_joint_states` 和 `read_frame` 收发，收到 `81` 后将载荷交给 `decode_joint_states`。调用 `send_positions_deg` 时传入完成坐标映射和限位的七轴角度。串口打开需要 pySerial，默认单次等待 50 ms，读取超时由调用方处理。接收时间可用于判断主机侧数据是否停更，每轴 CAN 采样年龄仍需由固件提供。[ttt/dm_motor_serial/__init__.py:92](ttt/dm_motor_serial/__init__.py#L92) [ttt/dm_motor_serial/requirements.txt:1](ttt/dm_motor_serial/requirements.txt#L1)

Windows 统一入口提供 PSO 交互仿真、PPO 已训练策略仿真和 Tracker 双目仿真三项。选择模式后可跳过外部连接，或输入 COM 口执行只读 Ping 与七轴帧检查。检查成功会释放串口并启动所选仿真，失败会显示错误并退出，可重新启动后选择离线模式。PONG 校验 MCU 联通，七轴状态帧校验协议结构。每轴实际反馈的新鲜度仍需用固件时间戳验证。[ttt/start.bat:8](ttt/start.bat#L8) [ttt/dm_motor_serial/__main__.py:23](ttt/dm_motor_serial/__main__.py#L23)


#### 4.7.6 arm4 变体与旋转夹爪适配

统一启动菜单依次选择仿真模式、arm4 变体和可选 USART 联通检查。原版、最终版、最终带夹爪版的单臂入口分别加载 `scene.xml`、`scene_final.xml`、`scene_final_gripper.xml`。Tracker 保留双目场景及其标定，通过同一变体表挂载两个所选机械臂本体。模型 XML 与 mesh 从本地 `models/arm4` 读取。[ttt/start.bat:27](ttt/start.bat#L27) [ttt/arm4_models.py:11](ttt/arm4_models.py#L11) [ttt/tracker/simulation.py:66](ttt/tracker/simulation.py#L66)

夹爪模型含七个臂轴和一个独立旋转夹爪轴 $q_8$。交互控制可单独调节第八轴。夹爪位置伺服的目标限位为 $\pm0.261799\,\mathrm{rad}$（约 $\pm15^\circ$），$K_p=2\,\mathrm{N\,m/rad}$，$K_v=0.12\,\mathrm{N\,m\,s/rad}$，关节执行力矩限幅为 $\pm2\,\mathrm{N\,m}$。其执行器输出服从 $\tau_8=\operatorname{clip}(K_p(q_{8,d}-q_8)-K_v\dot q_8,-2,2)$，与其余关节一起由 $2\,\mathrm{ms}$ 的 `implicitfast` 步长推进。提高刚度增强目标跟踪并可能加剧振荡，增大阻尼可抑制振荡但会降低响应速度。[models/arm4/arm4_final_gripper.xml:115](models/arm4/arm4_final_gripper.xml#L115) [models/arm4/arm4_final_gripper.xml:129](models/arm4/arm4_final_gripper.xml#L129) [models/arm4/arm4_final_gripper.xml:142](models/arm4/arm4_final_gripper.xml#L142)

带夹爪版使用刚性安装于第七连杆的 `gripper_reference` 站点作为末端位置，$p_{TCP}=p_7+R_7r_{TCP}$。参考点随臂轴运动，夹爪轴自身转动时参考点在第七连杆坐标系中保持固定。PSO 在七维臂轴空间求解，并在轨迹中保持夹爪指令。PPO 维持七维动作和 31/36 维观测，夹爪固定位于模型初始参考角，位姿观测沿用第七连杆姿态。夹爪版 PPO 任务为工具点到达，夹持任务需要独立的观测、动作与奖励定义。[models/arm4/arm4_final_gripper.xml:113](models/arm4/arm4_final_gripper.xml#L113) [ttt/dynamics_simulator.py:99](ttt/dynamics_simulator.py#L99) [ttt/interaction_panel.py:487](ttt/interaction_panel.py#L487) [ttt/PPO/arm_env.py:354](ttt/PPO/arm_env.py#L354)

PPO 训练和推断按变体查找权重。原版沿用既有目录，两个最终版使用各自的检查点和日志子目录。夹爪几何与载荷会改变动力学响应及工具点位，正式评估应使用对应变体训练的权重。USART 插件的批量命令和反馈仍使用固件的七轴格式。[ttt/PPO/train.py:510](ttt/PPO/train.py#L510) [ttt/PPO/test.py:320](ttt/PPO/test.py#L320)

#### 4.7.7 PPO 固定目标池与回合随机化

固定目标池保留历史局部训练首点，并在 arm4 初始末端邻域布置四个不同方向的目标。坐标为 MuJoCo 世界坐标，表中单位为毫米。[ttt/PPO/arm_env.py:63](ttt/PPO/arm_env.py#L63)

| 点号 | X | Y | Z |
|---|---:|---:|---:|
| 1 | 11.726928 | −35.017288 | 915.829176 |
| 2 | 55 | −29 | 900 |
| 3 | −43 | −29 | 900 |
| 4 | 6 | 20 | 900 |
| 5 | 6 | −78 | 900 |

批处理先选目标点数，再选训练模式。点数参数默认为 0，沿用所选模式的目标采样。选 $N\in\{1,\ldots,5\}$ 时启用前 $N$ 个点。回合 $k$ 重置时按 $I_k\sim\mathrm{Uniform}\{1,\ldots,N\}$ 独立有放回抽样，回合内 $p^*_t=g_{I_k}$ 恒定。相邻回合允许重复。训练种子决定新训练的抽样序列。固定点模式停用采样课程晋级，日志和检查点按点数、奖励及种子隔离。距离奖励模式的训后评估继续使用局部及阶段二目标集。[ttt/PPO/train_ppo.bat:8](ttt/PPO/train_ppo.bat#L8) [ttt/PPO/train.py:286](ttt/PPO/train.py#L286) [ttt/PPO/train.py:601](ttt/PPO/train.py#L601) [ttt/PPO/arm_env.py:261](ttt/PPO/arm_env.py#L261) [ttt/PPO/arm_env.py:342](ttt/PPO/arm_env.py#L342)

条件策略在观测中接收 $p^*$ 和误差向量 $p^*-f(q)$，距离 $d=\lVert p^*-f(q)\rVert_2$ 继续用于奖励与终止判据。固定池训练直接优化目标混合下的期望回报 $J_N(\theta)=N^{-1}\sum_{i=1}^{N}\mathbb{E}_{\pi_\theta}[\sum_{t=0}^{T-1}\gamma^t r_t\mid p^*=g_i]$。同一共享策略通过 PPO-Clip 更新，动作仍由位置伺服器跟踪，关节动力学与积分沿用本章配置。增加 $N$ 会扩大目标覆盖，并使同样回合数下每个目标的期望访问次数降为 $K/N$。选择 $N=1$ 可集中训练或诊断单点。[ttt/PPO/arm_env.py:290](ttt/PPO/arm_env.py#L290) [ttt/PPO/train.py:526](ttt/PPO/train.py#L526)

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

本机原有 Espressif Git 缺少 HTTPS remote helper，因此仓库上传工具采用 Git for Windows 官方发布的 MinGit 便携版。下载压缩包保存在 `.cache/git-portable-full.zip`，解压文件保存在 `.cache/git-portable/`，不安装到系统目录，也不修改系统 PATH。官方来源为 https://github.com/git-for-windows/git/releases/latest 。上述下载文件与工具均受 [.gitignore:1](.gitignore#L1) 排除，不随源程序上传；删除该缓存后不影响已保存的源码，但再次使用此便携工具需重新准备。
便携 Git 已成功下载并解压，验证版本为 2.56.1.windows.1，HTTPS 上传组件已可用。远程推送通过本机 Git Credential Manager 完成 GitHub 认证；登录授权在本机进行，不应将密码或令牌写入工程文件。

## Git 上传、下载与统一记录

### 使用入口与记录范围

双击工程根目录的 [git_sync.bat:1](git_sync.bat#L1)，打开图形窗口，点击上传、下载或检查同步状态按钮；带参数运行仍保留原命令行功能。入口使用 Anaconda t88，批处理文件以 GBK、无 BOM 保存；控制台切换 UTF-8 以显示中文。实际流程见 [git_sync.py:149](git_sync.py#L149)。不需要下载新依赖，优先使用工程内便携 Git，否则使用系统 Git，见 [git_sync.py:31](git_sync.py#L31)。

所有经该入口执行的操作统一追加至根目录 `GIT_SYNC_LOG.txt`，UTF-8 编码，每行一条 JSON 记录；最新记录在文件末尾。记录含带时区时间、操作编号、上传/下载/检查类型、开始及最终结果、版本说明、操作前版本、本地完整提交号、实时远程提交号、未提交文件清单及同步判断。记录机制见 [git_sync.py:74](git_sync.py#L74)。开始记录后若进程或系统异常退出，同一编号可能只有“开始”记录，应重新检查，不能据此认定成功。日志不保存密码、令牌或 Git 原始认证输出。

此日志为本机操作历史，不加入版本管理，以免每次写日志都产生新的待上传改动；依赖、缓存、训练产物继续受源码白名单排除，见 [.gitignore:1](.gitignore#L1)。网页、IDE、其他终端直接执行的 Git 操作不会自动写入此日志；后续统一使用上述入口。脚本不回填历史事件，也不后台定时同步。未来代操作也应使用此入口。

### 同步判定与文件保护

判断依据见 [git_sync.py:80](git_sync.py#L80)：只有实时查询成功、本地提交等于远程目标提交、当前处于目标分支且工作区干净，才标记“已同步”。提交相同但有未提交文件时，明确提示仍有本地改动未上传；提交不同时标记“未同步”；断网或查询失败标记“未知”，不把本机缓存的远程引用当作实时证明。检查范围为 Git 已跟踪或白名单允许的文件，忽略文件不参与判断。

上传要求填写版本说明，会将所有未被忽略的新增、修改、删除暂存并创建提交，再推送到目标分支；没有新改动时只推送现有提交。上传前应确认允许的文件全部属于本次版本，见 [git_sync.py:113](git_sync.py#L113)。推送失败时本地提交仍保留，下次上传可以重试，不强制覆盖远程历史。

下载要求工作区干净，仅接受快进更新；有本地修改或分支历史分叉时停止，不自动覆盖、不自动变基或创建合并提交。使用根目录 `.git_sync.lock` 防止并发操作；进程异常终止后，确认无同步操作运行再清理残留锁，见 [git_sync.py:149](git_sync.py#L149)。若最终结果为“未确认同步”，应恢复网络后重新检查；最终同步状态与操作结果需要一起阅读。

### 可调参数

| 参数 | 默认值 | 建议范围或使用约束 | 调整影响与位置 |
|---|---|---|---|
| `GIT_TIMEOUT` | 180 秒 | 60–600 秒 | 增大可容忍慢网和登录等待，但故障等待更久；减小会更早超时。[git_sync.py:27](git_sync.py#L27) |
| `QUERY_TIMEOUT` | 30 秒 | 10–120 秒 | 增大可容忍慢查询；减小更容易出现“未知”。[git_sync.py:28](git_sync.py#L28) |
| `REMOTE` / `BRANCH` | origin / main | 按实际仓库配置，保持本地分支一致 | 改变上传、下载及核验目标。[git_sync.py:29](git_sync.py#L29) |
| `LOG_PATH` | 根目录 GIT_SYNC_LOG.txt | 保持为本地忽略文件 | 改动后历史会分散到不同文件，建议保持默认。[git_sync.py:26](git_sync.py#L26) |

本功能只处理版本管理，不涉及机器人动力学、运动学、控制器或物理参数；既有核心算法专章保持原位。

### 图形同步按钮、实时进度与历史记录

[git_sync_gui.py:42](git_sync_gui.py#L42) 提供独立 Tkinter 窗口，无需启动机械臂仿真，也无需安装新依赖。双击 [git_sync.bat:1](git_sync.bat#L1) 打开窗口，填写版本说明后点击“同步到 GitHub（上传）”；“下载更新”和“检查同步状态”是独立按钮。上传仍包含全部未忽略的改动，使用前可点击检查按钮查看记录时的待提交清单。

后台工作线程执行 Git，队列传递进度，主线程以 `POLL_MS=100` 毫秒刷新界面，避免网络操作冻结窗口。Git 标准错误流实时显示打包、压缩、写入对象等阶段的百分比；等待网络、认证或远程版本核验时使用活动进度条。阶段百分比不等于整个同步任务完成率；只有推送结束并核验实时远程版本后才显示最终结果。轮询参数可在 50–500 毫秒调整，减小更及时但增加刷新频率，增大则反馈更慢。见 [git_sync_gui.py:22](git_sync_gui.py#L22) 和 [git_sync.py:36](git_sync.py#L36)。同一操作运行时禁用按钮，并阻止正常关闭窗口；系统强制结束仍可能中断操作，重新打开后应检查状态。

窗口展示最近一次有记录且版本核验一致的成功上传/下载时间、版本说明、版本号、文件新增/修改/删除清单，以及最近检查时的本地待提交文件。文件清单是操作前目标版本到操作后版本的净差异，不能表示每个中间提交的逐次编辑；历史对象不可用或操作前版本未知时会明确标注范围有限。旧日志缺少变更清单时不会补造记录，早期直接推送没有对应日志时显示暂无已记录成功传输，不代表从未上传。详情见 [git_sync_gui.py:103](git_sync_gui.py#L103)。当前进度中的认证信息进行脱敏，不写入统一历史日志。

### 手动触发与历史时间的含义

本工程此前没有配置周期性 Git 同步；原脚本只有手动上传、下载和状态检查，界面也不增加后台定时器。机械臂仿真是否运行与 Git 同步无关：用户可以在不启动仿真的情况下，由终端或同步窗口执行上传；关闭同步窗口后不会继续自动同步。保存源码只更新本地文件，不会自动提交或推送到 GitHub。

提交时间是本地创建版本的时间，远程成功上传时间以核验后的传输日志时间为准，两者可以不同。状态检查只查询版本并写入本地日志，不会上传改动，也不会改变仓库内容。若没有当时的成功上传记录，不应根据提交时间或一次状态检查推断上传发生时间。


### Git 同步回归验证

在临时工作仓库和本地裸远程中验证了干净工作区状态检查、上传后提交一致、快进下载、脏工作区拒绝下载、分叉拒绝下载、空版本说明拒绝上传、并发锁和 JSON Lines 日志。批处理参数入口已验证能传递退出码，Tk 窗口已验证可初始化。上传和下载的行为见 [git_sync.py:114](git_sync.py#L114)，同步判定见 [git_sync.py:81](git_sync.py#L81)，锁与日志流程见 [git_sync.py:149](git_sync.py#L149)，窗口初始化见 [git_sync_gui.py:190](git_sync_gui.py#L190)。
