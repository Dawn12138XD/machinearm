# arm4 机械臂仿真、视觉与实机控制

日常使用入口是 `control-arm/start.bat`。新目录自带 PySide6 控制平台、独立训练工具、arm4 模型与网格、PPO/SAC、双目定位和 STM32H723 固件。程序从本目录读资源，可把整个 `control-arm/` 搬到独立位置运行。环境使用 `D:\software\Anaconda\envs\t88\python.exe`，工程入口、菜单和实机标定顺序见工作台说明。[control-arm/start.bat:1](control-arm/start.bat#L1) · [control-arm/README.md:1](control-arm/README.md#L1)

[工程代码地图](CODE_MAP.md) · [Control2 操作指南](control2/README.md)

## 工作台入口

| 任务 | 入口和模块 |
| --- | --- |
| 纯仿真与实机 | 双击工作台启动脚本，或在 `control-arm` 下运行 `python -m control_arm`。界面始终有固定三维视口，左侧导航按任务选页。 [control-arm/control_arm/__main__.py:7](control-arm/control_arm/__main__.py#L7) |
| 关节、PSO、PPO/SAC | 关节输入、空间目标和算法提交给每臂控制权管理器。训练从菜单 **5** 或 `python -m control_arm.training` 独立启动。 [control-arm/control_arm/runtime.py:147](control-arm/control_arm/runtime.py#L147) · [control-arm/control_arm/training.py:199](control-arm/control_arm/training.py#L199) |
| 双目 | 菜单 **3** 打开双臂仿真。左侧三维视口显示相机和黄色感知球，右侧上下排列左右 RGB。框选并定位成功后显示同帧真值、解算坐标、差值范数、检测置信度和青色目标框。 [control-arm/control_arm/pages.py:1177](control-arm/control_arm/pages.py#L1177) |
| 实机串口与标定 | 菜单 **4 → 1** 连接 COM 后，使用板卡 Flash 将已标定的单臂映射到三维视口。菜单 **4 → 2** 打开双臂，分别连接、加载各臂标定。菜单 **1 → 2** 查询七轴原始角。[标定数据流](control-arm/README.md#数据流与实现) |
| Control2 姿态映射与限幅 | 双击 [control2/start.bat:31](control2/start.bat#L31) 选 **2**，或从工作台选 **7**。预览双臂夹爪，连接后只读回读，分别保存映射与限幅。 [Control2 数据流与实现](control2/CODE_MAP.md#核心数据流) |
| Control2 实机关节角度控制 | 双击 [control2/start.bat:27](control2/start.bat#L27) 选 **1**，或从工作台选 **8**／**4 → 3**。分别连接两臂。没有有效上位机限幅时按板端 Flash 与模型行程交集限位，仍可使能并拖动目标滑块；完成标定后保留并优先使用上位机有效限幅。 [Control2 数据流与实现](control2/CODE_MAP.md#核心数据流) |
| 模型、档案和导出 | 模型页导入 MJCF/URDF，编辑组件树、控制组和固定 TCP，按采样时刻查询坐标。选择版本可先核验文件、模型、设备及算法兼容性，然后显式加载。监测输出带会话和单位的 CSV/JSON，加载场景会保存前一会话的曲线缓冲。 [工作台装配操作](control-arm/README.md#组件树装配) · [control-arm/control_arm/model.py:241](control-arm/control_arm/model.py#L241) · [control-arm/control_arm/compatibility.py:57](control-arm/control_arm/compatibility.py#L57) |

Control2 菜单 **3** 打开一次性 XYZ 点位控制，默认纯软件仿真。交互与执行约定见 [PSO 空间点位控制软件设计](control2/PSO空间点位控制软件设计_双模式完整版.md)。

工作台的界面、算法、状态与执行文件按功能列在 [Control Arm 数据流与实现](control-arm/README.md#数据流与实现)。鼠标按键、PSO 开始及双目框选顺序见 [PSO 目标球与双目框选](control-arm/README.md#pso-目标球与双目框选)。

Control2 在默认双臂夹爪场景中可用原版达妙 H7 逐轴控制。已保存匹配的设备和电机 ID 时，即使上位机限幅尚未完成，也可从菜单 **1** 连接后使能，按板端 Flash 软限位与模型行程交集限位并拖动目标滑块。从菜单 **2** 验证映射并保存本地上下限和安全余量，失能并释放串口后从菜单 **1** 重连，已保存的限幅会保留并优先用于位置控制。原版使用 USB 序列号匹配档案、`0x81` 反馈和 `0x01` 使能，扩展版使用 `0x84` 反馈和受保护指令。实机串口可用诊断入口核对心跳、状态、Flash 与逐轴命令的拒绝应答。[control2/h7_link.py:51](control2/h7_link.py#L51) · [Control2 数据流与实现](control2/CODE_MAP.md#核心数据流) · [实机发送和应答核验](control2/H7_PROTOCOL.md#实机发送和应答核验)

从 `control-arm/start.bat` 选 **4 → 1** 进入 `arm4` 单臂实机。在硬件页选实际 COM 并连接。原版 H7 的 `0x81` 反馈支持查看原始角与三维姿态。带身份和 CAN 年龄的 `0x84` 支持工作台运动。需要运动时，连接并核验设备档案，加载已有标定或保存 H7 运动标定，再确认零位、使能所需轴并提交目标。选 **4 → 2** 或 **1 → 3** 进入 `arm4_final_gripper` 双臂实机，分别加载两臂标定，双臂运动使用两侧新鲜反馈。[control-arm/start.bat:94](control-arm/start.bat#L94) · [实机操作说明](control-arm/README.md#实机连接标定与存零) · [固件协议](control-arm/firmware/README.md#串口协议)

在「标定 → 达妙 H7 板卡 Flash 标定」查看当前下垂零偏、极性和逐轴软限位。使用 `0x84` 的板卡可在登记后从工作台写入标定，等待 ACK 和匹配回读，确认三维模型已更新。原版 H7 继续由达妙网页写入，关闭网页串口后在工作台重新连接读取。部分轴反馈无效时，视口列出轴号，硬件表标记 CAN 离线。[H7 操作](control-arm/README.md#达妙-h7-板卡-flash-标定) · [H7 数据流](control-arm/README.md#数据流与实现)

手动标定从菜单 **4 → 1** 或 **4 → 2** 进入。绑定板卡后，在「标定 → 进入手动标定预览」按实际装配记录模型参考姿态、逐轴方向、倍率和限位。实体臂须失能并有支撑。[标定操作](control-arm/README.md#实机连接标定与存零) · [标定数据流](control-arm/README.md#数据流与实现)

单臂实机加载现有标定并同步姿态后，进入「空间 → PSO → 手动 XYZ／目标球」。拖动蓝球会同步更新 XYZ。确认零位、使能所需轴并点「开始跟踪」后，继续拖球可在线更新实体臂的目标。反馈过期时停止跟踪，恢复同步后需重新开始。[单臂实机拖球](control-arm/README.md#pso-目标球与双目框选) · [control-arm/control_arm/runtime.py:1025](control-arm/control_arm/runtime.py#L1025)

## 机器人动力学、运动学与控制算法

达妙 Flash 映射直接使用板卡下垂零偏 $m_0$ 和极性 $s$，`arm4` 的参考角 $q_0=(-69,-88,0,0,0,0,0)^\circ$，倍率 $r=1$。实时角和运动档案都按 $q=q_0+(m-m_0)/(sr)$ 换算。运动时对换算后的电机角端点排序，得到关节行程 $[q_{\min},q_{\max}]$。电机角端点取该板卡当前 Flash 限位，手动档案取实测电机行程与板端限位的交集。关节控制、PSO 和串口编码使用区间 $[q_{\min}+\delta,q_{\max}-\delta]\cap[q_{\mathrm{MJCF,min}},q_{\mathrm{MJCF,max}}]$，其中 $\delta$ 为关节制动余量。[control-arm/control_arm/hardware.py:39](control-arm/control_arm/hardware.py#L39)

### 运动链、坐标和 TCP

世界系右手约定为 X 前、Y 左、Z 上。双臂使用 T 型躯干，各臂相对横梁原点在 $Y=\pm0.16\,\mathrm m$ 处安装，默认绕 X 轴旋转 $\mp\pi/2$。独立场景保留 arm4 原版、最终版和最终带夹爪版。关节表用稳定名称映射到 MuJoCo 的关节、位置、速度与执行器地址，球关节和自由关节保留识别，在缺少独立位置伺服时禁用自动角度控制。固定和未参与算法的关节仍保留在完整 FK 状态中。[control-arm/control_arm/backend/upper_body.xml:17](control-arm/control_arm/backend/upper_body.xml#L17) · [control-arm/control_arm/model.py:49](control-arm/control_arm/model.py#L49)

内置 `arm4` 实机场景按达妙网页的单臂安装方式横装基座。网页使用 Y 轴向上，换成工作台 Z 轴向上后，底座旋转为 $R_x(90^\circ)R_y(90^\circ)$，原点为 $(0,0,0.62)\,\mathrm m$。世界坐标中的模型、TCP 和 PSO 使用同一个基座变换。已有以旧竖装场景记录的世界 XYZ 目标需重新量取。纯仿真按 MJCF 的安装定义加载。[control-arm/control_arm/model.py:32](control-arm/control_arm/model.py#L32) · [达妙网页单臂安装](ttt/dm-motor-h7/arm_control_panel.html#L2358)

若 $T_{WA}$、$T_{WB}$ 是同一状态的世界变换，$T_{AB}=T_{WA}^{-1}T_{WB}$。方向向量只乘旋转，位置还需平移。关节坐标原点取当前锚点，姿态取子刚体姿态。标准 TCP 的位置和姿态来自同一个刚体或站点。对配置在锚点 $A$ 上的固定 TCP，$T_{WT}=T_{WA}T_{AT}$。若锚点是刚体 $B$ 上已有的站点，还需 $T_{BT}=T_{BA}T_{AT}$。模型编译时把复合变换写入 TCP 站点，运行坐标注册、视口和 PSO 都读取该站点。指尖 TCP 的名义 J7 局部偏移为 $(0.140,-0.081,0.015)\,\mathrm m$。双目光学坐标采用 X 右、Y 下、Z 前，与 MuJoCo 相机方向相差 $\operatorname{diag}(1,-1,-1)$。实机 TCP 是新鲜电机反馈的 FK 估计。轨迹求解、标定预览、显示数据和计算状态使用各自的 MuJoCo 数据区。[control-arm/control_arm/model.py:134](control-arm/control_arm/model.py#L134) · [control-arm/control_arm/model.py:325](control-arm/control_arm/model.py#L325) · [control-arm/control_arm/backend/dual_arm_model.py:19](control-arm/control_arm/backend/dual_arm_model.py#L19)

通用组件树中，设 $P$ 为父安装接口，$B$ 为子模型原点，$M$ 为子安装接口。输入的相对安装位姿为 $T_{PM}$，则子模型的世界位姿 $T_{WB}=T_{WP}T_{PM}T_{BM}^{-1}$。界面用米和固定轴 XYZ 顺序的角度编辑 $T_{PM}$，档案用米和 `wxyz` 单位四元数保存。子接口固定于子模型基体，父接口可随其关节运动。MuJoCo 编译时以组件 ID 为整个组件的对象及引用加前缀，同一模型可实例化多次。初始接触检查允许 2 mm 内的名义接触和显式许可的刚性接口几何体对。正式树版本记录在 `control-arm/local/scenes`，加载时重查组件资源，运行期使用同一个物理场景。 [control-arm/control_arm/assembly.py:169](control-arm/control_arm/assembly.py#L169) · [control-arm/control_arm/model.py:633](control-arm/control_arm/model.py#L633)

自定义控制组用稳定名称和配置顺序选取独立位置驱动的旋转轴。对于标量关节向量 $q$ 和选择矩阵 $S$，PSO 从 $Sq$ 提取搜索变量，将候选 $x$ 以 $q+S^\top(x-Sq)$ 放回完整姿态做 FK 与碰撞检查。手动轴、固定轴和未分配轴均保留完整状态。世界目标旋转以 $R^*_{WT}=R_{\rm axis}(\Delta\varphi)R_{WT}$ 更新姿态并保留位置。部件相对变换使用同一个实时或历史采样，历史查询只匹配同会话中有效的采样时间。[control-arm/control_arm/model.py:91](control-arm/control_arm/model.py#L91) · [control-arm/control_arm/model.py:157](control-arm/control_arm/model.py#L157) · [control-arm/control_arm/viewport.py:408](control-arm/control_arm/viewport.py#L408)

### 独立标定的关节映射与限幅

菜单 **7** 在静止的同一反馈帧采集电机参考角 $m_0$，并配对人工摆放的模型角 $q_0$。以度计算

$$
q=q_0+\frac{m-m_0}{sr},\qquad m=m_0+sr(q-q_0),\qquad s\in\{-1,+1\},\quad r>0.
$$

将电机上下限 $m_-,m_+$ 分别代入并排序得到区间 $[q_-,q_+]$。匹配同一设备与电机 ID、人工通过映射验证并填入模型侧安全余量 $\delta$ 后，计算 $[q_-+\delta,q_+-\delta]\cap[q_{\mathrm{MJCF,min}},q_{\mathrm{MJCF,max}}]$。仅保存包含 $q_0$ 且宽度大于零的有效输出范围。该公式适用于连续角度与线性独立传动。验证视图直接用换算后的角度更新正向运动学，超模型限位时如实显示并提示。[control2/pose_calibration.py:37](control2/pose_calibration.py#L37) · [control2/pose_calibration.py:208](control2/pose_calibration.py#L208)

Control2 目标以模型度提交，转换为弧度交给五次规划。目标滑块始终可编辑，无法发送时仅暂存。有效范围内用输入角度，超限取边界。快速输入只保留各轴最新目标，运动中从已执行参考接续。接续无解时撤销旧轨迹并请求保持，等新鲜静止反馈后从实测角规划最新目标。轨迹时钟随串口应答推进，每组最多 50 ms。按实测角检查下一采样点，超过 0.20 rad 时保持当前参考，实测跟上后继续；此时修改目标会先保持，确认静止后从实测角重新规划。无暂存目标时，使能确认后目标显示使能瞬间的实测角，只有手动移动过的轴才会进入位置指令。首次规划从该轴实测状态起步，已有指令的轴从上一参考的 $(q,\dot q,\ddot q)$ 接续。按传动倍率 $r$ 约束模型速度和加速度，分别取 $\min(0.35,1.5/r)$ rad/s 与 $\min(0.75,3.5/r)$ rad/s²。规划使用已验证标定交集（或未标定时使用板端 Flash 软限位与模型行程交集），参考先按模型有效范围裁剪，再换算为电机度并复核板端边界。反馈姿态经逆映射只用于实测显示及控制检查。[control2/joint_control.py:357](control2/joint_control.py#L357) · [control-arm/control_arm/trajectory.py:63](control-arm/control_arm/trajectory.py#L63)

### 动力学、执行器和停止

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau_a+\tau_\mathrm{passive}+\tau_\mathrm{gravcomp}+J_c^\top\lambda .
$$

单轴位置伺服的传动长度为 $l_i=g_iq_i$，送给执行器的参考为 $u_i=g_iq_{\mathrm{ref},i}$。执行器生成位置误差与阻尼力，受模型控制和力矩范围约束。双臂装配在运动刚体设 `gravcomp=1`。单臂一般控制以 `qfrc_bias` 提供补偿，匹配旧策略的仿真则使用训练模型的原始力学语义。MuJoCo 使用 2 ms `implicitfast`，碰撞接触依模型软约束和障碍掩码。规划另外在完整场景上以凸几何距离进行离散筛查，实际停止和防坠依硬件验证。[control-arm/control_arm/model.py:585](control-arm/control_arm/model.py#L585) · [control-arm/control_arm/runtime.py:1069](control-arm/control_arm/runtime.py#L1069) · [control-arm/models/arm4/arm4_final_gripper.xml:129](control-arm/models/arm4/arm4_final_gripper.xml#L129)

用户角 $\theta$、模型角 $q$、电机角 $m$ 经统一单位后，标定关系为

$$
q=q_0+\frac{m-m_0}{sr},\qquad
\theta=q-q_0,\qquad
m=m_0+sr(q-q_0),\quad s\in\{-1,+1\},\;r>0.
$$

实测电机限位映射到模型后对端点排序，再从两端扣制动余量并与模型限位求交。实机显示用反馈填入运动学状态，只推进 FK。控制权撤销会收回待发参考。实体轴过期时保留最后一帧有效模型姿态。主板内部由 $v^*=\operatorname{clip}(8(q^*_{\mathrm{motor}}-q_{\mathrm{board}}),\pm v_{\max})$ 生成速度并限制加速度，MIT 控制器根据位置和速度参考产生力矩。[control-arm/control_arm/hardware.py:61](control-arm/control_arm/hardware.py#L61) · [control-arm/control_arm/runtime.py:1102](control-arm/control_arm/runtime.py#L1102) · [control-arm/firmware/main.c:747](control-arm/firmware/main.c#L747)

手动标定先锁定参考姿态 $(q_0,m_0)$。以相同角度单位记录同一轴相对零位的偏移 $(\Delta q_+,\Delta m_+)$ 和 $(\Delta q_-,\Delta m_-)$，其中 $\Delta q_+>0$、$\Delta q_-<0$。两个电机偏移须异号，倍率 $k_\pm=\Delta m_\pm/\Delta q_\pm$ 的差值不得超过较大绝对值的 20%。通过后用 $k=(\Delta m_+-\Delta m_-)/(\Delta q_+-\Delta q_-)$ 确定方向 $s=\operatorname{sign}(k)$ 和倍率 $r=|k|$。电机软限位以电机角存储，应用时换算为模型角。[control-arm/control_arm/runtime.py:563](control-arm/control_arm/runtime.py#L563)

### 五次轨迹和在线重规划

静止起止使用 $q(t)=q_s+(q_g-q_s)(10u^3-15u^4+6u^5)$，$u=t/T$。最大速度、加速度和 jerk 分别为 $1.875|\Delta q|/T$、$10|\Delta q|/(\sqrt3T^2)$、$60|\Delta q|/T^3$。重规划以当前执行参考的 $q,\dot q,\ddot q$ 作起点，终点速度和加速度为零，联立六个边界条件求系数。用导数的实根及区间端点检查全段解析极值，再以关节变化率限制几何采样间隔。规划成功后由控制循环采样，目标、参考和实际三个量分别记录。碰撞候选、限位外起点或跟随误差过大的参考会被拒绝。[control-arm/control_arm/trajectory.py:63](control-arm/control_arm/trajectory.py#L63) · [control-arm/control_arm/runtime.py:554](control-arm/control_arm/runtime.py#L554)

### PSO 点位和位姿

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

### PPO 和 SAC

位置观测由归一化七轴模型角和速度、末端位置、目标位置、相对误差、距离、七维上一动作组成，共 31 维。PPO 位姿观测再加入四元数和测地角误差，共 36 维。旧 PPO 对最终模型采用 `gripper_reference` 位置、J7 姿态。训练和部署公用观测、动作映射和在线限制，对七维动作 $a$ 首先计算 $q^*=\operatorname{clip}(q_{\mathrm{actual}}+0.05a,q_{\min},q_{\max})$，然后以 20 ms 切片计算有限速度、加速度和制动距离允许的下一参考。策略观测保持模型本身的角度语义。训练环境复用了 arm4 物理子步和奖励，策略包附带模型哈希、TCP、周期、网络、格式和动作契约。[control-arm/control_arm/rl_contract.py:13](control-arm/control_arm/rl_contract.py#L13) · [control-arm/control_arm/policy.py:27](control-arm/control_arm/policy.py#L27)

PPO 用 $\hat A_t$ 的 GAE 估计和比率 $r_t=\pi_\theta(a_t|s_t)/\pi_{\theta_{\rm old}}(a_t|s_t)$ 计算裁剪目标 $\mathbb E[\min(r_t\hat A_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)]$，并联合价值回归与熵项。默认 $\gamma=0.99$、$\lambda=0.95$、$\epsilon=0.2$。SAC 用回放池、双 Q 和重参数化 Actor，目标 $y=r+\gamma(1-d)[\min_j\bar Q_j(s',a')-\alpha\log\pi(a'|s')]$，默认 Polyak 系数 $\tau=0.005$。训练默认学习率 $3\times10^{-4}$。PPO 和迁入 SAC 的自适应调度以毫米误差窗口识别平台或震荡，触发时乘 0.75，最低 $10^{-5}$。真实验证需测到持续满足策略周期的新鲜反馈。[control-arm/control_arm/backend/ppo/ppo_agent.py:236](control-arm/control_arm/backend/ppo/ppo_agent.py#L236) · [control-arm/control_arm/backend/sac/sac_agent.py:116](control-arm/control_arm/backend/sac/sac_agent.py#L116)

### 双目定位与历史验证

对于双目焦距 $f_x$、基线 $B=0.12\,\mathrm m$、水平视差 $d=u_L-u_R$，三角测距 $Z=f_xB/d$，反投影 $X=(u_L-c_x)Z/f_x$、$Y=(v_L-c_y)Z/f_y$，再由左光学系变换到世界。YOLO 和 ByteTrack 分侧跟踪，用户框选与显示当时的检测帧匹配。定位经置信度、垂直残差、视差和年龄检查后输出，空间目标保留原光学坐标系、采集帧编号和采集时刻。半径 $r=0.13\,\mathrm m$ 的球体框中心修正使用 $Z=(Z_{\mathrm{box}}+\sqrt{Z_{\mathrm{box}}^2+4r^2})/2$，横纵坐标用原 $Z_{\mathrm{box}}$ 去除轮廓中心投影偏差。历史双目 83 个有效样本离线修正的轴向 RMSE 由 12.91 mm 降至 7.76 mm。[control-arm/control_arm/backend/tracker/service.py:105](control-arm/control_arm/backend/tracker/service.py#L105) · [control-arm/control_arm/backend/tracker/triangulation.py:5](control-arm/control_arm/backend/tracker/triangulation.py#L5) · [control-arm/control_arm/runtime.py:776](control-arm/control_arm/runtime.py#L776)

内置双臂场景的左右相机中心位于世界 $(0.08,\pm0.06,0.78)\,\mathrm m$，朝世界 $+X$，三维外壳与相机中心使用相同的 MJCF 安装坐标。双目线程在同一个模型的独立数据区中复制每帧关节姿态和黄色感知球位置。左右图像由该状态采集，解算后的世界坐标 $\hat p_W$ 与同帧球心 $p_W$ 的差为 $e_W=\hat p_W-p_W$，视觉页显示 $\lVert e_W\rVert_2$。模型球心仅用于误差计算，发布给空间控制的是通过质量检查的视觉估计。[control-arm/control_arm/backend/upper_body.xml:27](control-arm/control_arm/backend/upper_body.xml#L27) · [control-arm/control_arm/backend/tracker/simulation.py:41](control-arm/control_arm/backend/tracker/simulation.py#L41) · [control-arm/control_arm/backend/tracker/evaluation.py:10](control-arm/control_arm/backend/tracker/evaluation.py#L10)

有效定位帧用青色框标出左右图中参与三角测量的配对目标。设左右检测分数为 $c_L,c_R\in[0,1]$，双目检测置信度取 $\min(c_L,c_R)$，默认有效定位门限为 0.30。视觉页用百分比显示三者。[control-arm/control_arm/backend/tracker/default.yaml:11](control-arm/control_arm/backend/tracker/default.yaml#L11) · [control-arm/control_arm/backend/tracker/service.py:272](control-arm/control_arm/backend/tracker/service.py#L272) · [control-arm/control_arm/pages.py:1131](control-arm/control_arm/pages.py#L1131)

旧训练环境冻结权重的 200 个局部目标，驻留成功率 100%、均值 10.01 mm、中位数 11.29 mm、P90 12.77 mm。相同权重在 200 个阶段 2 目标上的成功率为 0%，均值 158.47 mm、中位数 158.46 mm、P90 234.72 mm。固定重置和确定性动作的历史复测中，同一目标在 200 次重复中于第 84 步终止，误差 10.427087 mm。另一首训练目标复测在第 63 步终止，误差 11.929050 mm。新版增加在线约束，需使用新版训练与评估数据核验性能。[control-arm/control_arm/training.py:33](control-arm/control_arm/training.py#L33)

两组独立评估使用种子 30000–30199，终点取成功终止或第 200 步。局部组样本标准差 2.94 mm、偏度 −0.87，Shapiro–Wilk 检验 $W=0.8867, p=3.86\times10^{-11}$。阶段 2 组的对应指标为 58.62 mm、0.43、$W=0.9821, p=0.0121$。固定目标重复验证的样本标准差为零，误差分布退化为单点。


## MuJoCo Playground

#### MuJoCo Playground 独立仿真验证

Windows 下双击 [mujoco_playground/start.bat:1](mujoco_playground/start.bat#L1) 打开中文启动菜单。批处理以 GBK、无 BOM 保存，启动时切换到控制台代码页 936，退出时恢复调用前的代码页。重定向到文件或管道的 Python 输出也使用 GBK。见 [mujoco_playground/start.bat:7](mujoco_playground/start.bat#L7)。

主菜单提供交互向导、三种 3D 模型预览、Franka Panda SAC 回放、无头仿真基准、Cartpole PPO 回放及官方环境清单。正弦预览使用原生 MuJoCo，直接写入执行器指令并调用 `mj_step`。交互向导也可选择 MJX，按环境控制周期推进并将位置、速度与仿真时间同步到桌面窗口。Cartpole 回放的动作由已保存的 PPO 网络生成。[mujoco_playground/start.bat:27](mujoco_playground/start.bat#L27) [mujoco_playground/launcher.py:501](mujoco_playground/launcher.py#L501) [mujoco_playground/launcher.py:454](mujoco_playground/launcher.py#L454) [mujoco_playground/launcher.py:872](mujoco_playground/launcher.py#L872)

G1 和 Go1 的原生关节预览分别从 `knees_bent` 与 `home` 关键帧初始化。每个执行器的位置指令为 $u_i = u_{i,\mathrm{key}} + A a_i$，其中 $A = 0.05\,\mathrm{rad}$，$a_i$ 是归一化预览信号。相机跟随机器人根部并显示机身网格。当根部高度低于初始高度的 82%，或根部局部竖直轴与世界竖直轴夹角的余弦低于 0.85 时，预览恢复关键帧并保留累计仿真时间。增大 $A$ 会加大关节摆幅，增大高度比例或竖直轴余弦下限会更早触发恢复。[mujoco_playground/launcher.py:125](mujoco_playground/launcher.py#L125) [mujoco_playground/launcher.py:507](mujoco_playground/launcher.py#L507)。

`mujoco_playground/` 保存官方主分支源码快照 `7c2f1c01bd30ff3be20086118ca6b4deadb0f42b`。主分支 1.1.0 要求 Python 3.12–3.14、MuJoCo 4.0+ 和 PyTorch 2.7+，见 [mujoco_playground/pyproject.toml:5](mujoco_playground/pyproject.toml#L5) 与 [mujoco_playground/pyproject.toml:20](mujoco_playground/pyproject.toml#L20)。本地验收选用兼容 Python 3.11 的 `playground 0.0.5`。隔离环境位于 `.cache/playground-t88`，继承 Anaconda t88 的 MuJoCo 3.4.0 与 NumPy，额外依赖装在隔离环境中。关键版本统一记录在 [.cache/playground-constraints.txt:1](.cache/playground-constraints.txt#L1)。

菜单 `[6]` 运行兼容版的 `CartpoleBalance`，默认执行 200 个正弦输入控制步。无头基准在 JAX CPU 后端编译并执行状态转移。[mujoco_playground/start.bat:75](mujoco_playground/start.bat#L75) [mujoco_playground/launcher.py:560](mujoco_playground/launcher.py#L560)。以下零输入验收采用 `zero` 动作模式。设 $s_k$ 为仿真状态、$u_k=0$ 为执行器命令，控制步进为 $s_{k+1}=\Phi_{h}^{N}(s_k,u_k)$，其中 $N=\operatorname{round}(\Delta t_{\mathrm{ctrl}}/h)$，$h$ 是物理子步长。默认 $h=\Delta t_{\mathrm{ctrl}}=0.01\,\mathrm{s}$，一次控制步包含一个物理子步，100 步对应 1 秒。验收检查观测和奖励的有限性，覆盖环境重置、JIT 编译与物理步进。子步实现见 [.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py:155](.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py#L155)，任务配置见 [.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/dm_control_suite/cartpole.py:46](.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/dm_control_suite/cartpole.py#L46)。

固定控制周期时，缩小 `sim_dt` 并保持 `ctrl_dt/sim_dt` 为整数可增加物理子步数，提高时间分辨率，同时增加开销。增大 `ctrl_dt` 会减慢动作更新。示例采用上游默认值。主工程 arm4 的 `implicitfast` 步长为 0.002 秒，见 [models/arm4/arm4.xml:54](models/arm4/arm4.xml#L54)。

本地 CPU 验收中，`CartpoleBalance` 完成 100 步，末步观测维度为 5，奖励约为 0.53894。原 t88 环境加载 arm4 完成 100 步，7 个关节的位置均为有限值，仿真时间达到 0.2 秒。兼容版导入所需的 Menagerie 模型资源使用上游固定提交 `14ceccf557cc47240202f2354d684eca58ff8de4`，已部署在隔离环境的 `external_deps` 中，见 [.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py:34](.cache/playground-t88/Lib/site-packages/mujoco_playground/_src/mjx_env.py#L34)。

`PandaPickCube` 也通过 CPU 仿真验收。默认控制周期 0.020 秒，物理子步长 0.005 秒，每个控制周期包含 4 个子步。零输入执行 10 个控制周期后，观测和奖励均为有限值。此验收覆盖抓取场景的模型加载与接触场景步进。

Playground 的 PPO 训练把环境、封装器和域随机化函数交给 Brax。Brax 以种子生成训练与评估各自的随机键，向量化时为每个并行环境分配一个键。Go1 等启用域随机化的任务使用独立评估环境，避免训练和评估在 JAX 追踪时共用被替换的 MJX 模型。控制动作重复次数 `action_repeat` 同时用于环境封装与 Brax 的步数统计。[mujoco_playground/launcher.py:722](mujoco_playground/launcher.py#L722)。

#### Franka Panda 桌面抓放预训练回放

菜单 `[3]` 加载 **Franka Trajectory RL** 提交 `fdf9744f7830c27cc9aad8d7667b7f93aaee1d71` 的 Franka Panda 桌面、圆形托盘、40 mm 方块和五个 SAC 检查点。一次随机重置后依次执行 `approach → grasp → lift → place_cart → home`。各阶段使用自己的观测和目标，切换时继承上一阶段的 MuJoCo 完整积分状态，随后重算观测。全程使用夹爪和方块之间的接触，`cube_to_hand` 焊接约束处于停用状态。[mujoco_playground/panda_replay.py:149](mujoco_playground/panda_replay.py#L149) [mujoco_playground/panda_replay.py:199](mujoco_playground/panda_replay.py#L199) [已发布模型](https://github.com/FCan91/franka-ee-tracking-rl/tree/fdf9744f7830c27cc9aad8d7667b7f93aaee1d71/models)

上游逐阶段训练 Stable-Baselines3 `SAC/MultiInputPolicy`。SAC 在连续动作空间最大化折扣奖励与策略熵之和 $\mathbb{E}[\sum_t\gamma^t(r_t-\alpha\log\pi(a_t\mid o_t))]$。训练器支持从上一阶段录制的终态初始化，以示范轨迹预填经验池，并在启用 HER 的阶段用未来达到的状态重新标注目标。Cartesian 放置阶段使用稠密奖励和普通字典经验池。回放取高斯 actor 均值的压缩动作 $a_t=\tanh\mu_\theta(o_t)$，CPU 上确定性推理。训练代码、示范生成器及阶段终态采集方法均公开。[训练入口](https://github.com/FCan91/franka-ee-tracking-rl/blob/fdf9744f7830c27cc9aad8d7667b7f93aaee1d71/scripts/train_stage.py) [示范生成](https://github.com/FCan91/franka-ee-tracking-rl/blob/fdf9744f7830c27cc9aad8d7667b7f93aaee1d71/scripts/generate_stage_demos.py) [阶段终态采集](https://github.com/FCan91/franka-ee-tracking-rl/blob/fdf9744f7830c27cc9aad8d7667b7f93aaee1d71/scripts/collect_end_states.py)

物理步长为 $h=0.002\,\mathrm{s}$，每个控制周期用 `implicitfast` 积分 25 个子步。关节模式使用 $q_{\mathrm{cmd}}=\operatorname{clip}(q+0.05a_{1:7},q_{\min},q_{\max})$，夹爪指令由 $a_8\in[-1,1]$ 映射为 $u_g=255(a_8+1)/2$。XML 中的仿射关节执行器实现 $\tau_i=K_{p,i}(q_{\mathrm{cmd},i}-q_i)-K_{v,i}\dot q_i$。放置模式用前三维动作生成 $\Delta x=0.02a_{1:3}$，再通过平移雅可比的阻尼最小二乘 $\Delta q=J^\top(JJ^\top+0.05^2I)^{-1}\Delta x$ 得到关节增量，第四维直接控制夹爪。双指的接触力和摩擦力通过 $J_c^\top f_c$ 进入 MuJoCo 的广义力平衡。[物理步进](.cache/panda-sac-fdf9744/upstream/src/env/arm_env.py#L257) [关节执行器](.cache/panda-sac-fdf9744/upstream/assets/franka/mjcf/panda.xml#L266) [Cartesian 放置](.cache/panda-sac-fdf9744/upstream/src/env/stage_envs.py#L974)

验收从 MuJoCo 状态读取方块位置和实际接触。抬升时要求双指同时接触、方块脱离托盘且高度较初始值增加至少 40 mm。完整成功还要求放置和归位均结束，归位后方块受托盘支撑、夹爪已松开，方块速度小于 $0.05\,\mathrm{m/s}$，且中心与固定目标 $(0.500,0,0.0715)\,\mathrm{m}$ 的三维距离小于 30 mm。原场景在托盘中心周围对初始方块 XY 各施加 ±10 mm 扰动，初始关节也有 ±0.05 rad 扰动。[mujoco_playground/panda_replay.py:186](mujoco_playground/panda_replay.py#L186) [原场景重置](.cache/panda-sac-fdf9744/upstream/src/env/arm_env.py#L218)

| t88 CPU 无头回合，种子 0–199 | 次数 |
| --- | ---: |
| 通过接近阶段 | 197/200 |
| 实测双指接触 | 190/200 |
| 实测夹持抬升 | 105/200 |
| 完成放置并归位 | 104/200 |
| 通过最终落盘检查 | **94/200（47.0%）** |

成功回合的最终误差为 4.0–29.8 mm，中位数 15.0 mm。默认种子 `0` 抬升 70.0 mm，最终误差 14.0 mm。主要失败出现在抬升阶段（92/200）。方块初始 XY 偏移的四个象限 `(+,+)`、`(+,-)`、`(-,+)`、`(-,-)` 分别成功 21/44、26/54、23/46、24/56。统计覆盖固定托盘目标及上述初态扰动。[mujoco_playground/panda_replay.py:300](mujoco_playground/panda_replay.py#L300)

Playground `PandaPickCube` 的 SLM Lab PPO 来自 `1adfde3` 和 `playground 0.1.0` 的 MJWarp 训练。发布包缺少 GPU 观测运行均值和方差。使用训练版本资产、MuJoCo CPU 后端、原高斯采样及多种统计估计复测，未出现持物到达目标。另测 `mujoco-panda-pnp` 的 200k 步货架 TQC 与原始 `VecNormalize`，20 个种子在确定性和随机采样下均未成功。该货架策略最小目标误差为 590.5 mm。[SLM Lab 训练配置](https://huggingface.co/datasets/SLM-Lab/benchmark/blob/main/data/ppo_playground_loco_pandapickcube_2026_03_15_023744/ppo_playground_loco_pandapickcube_t0_spec.json) [货架 TQC 来源](https://github.com/mengfei0517/mujoco-panda-pnp)

## 源码范围与依赖

Control Arm 的 Python、固件和基础模型资源随工程提供。工作区标定、运行记录、训练输出、旧实验检查点和构建产物存放在各自本机目录。新版目录迁移见 [control-arm/README.md:1](control-arm/README.md#L1)。

Git 同步工具优先使用工程内 `.cache/git-portable/` 的 Git for Windows MinGit，找不到时使用系统 Git。远程认证由本机 Git 凭据管理完成。[git_sync.py:35](git_sync.py#L35) · [Git for Windows MinGit 发行页](https://github.com/git-for-windows/git/releases)

## Git 上传、下载与统一记录

### 使用入口与记录范围

双击工程根目录的 [git_sync.bat:1](git_sync.bat#L1)，打开图形窗口，点击上传、下载或检查同步状态按钮；带参数运行仍保留原命令行功能。入口使用 Anaconda t88，批处理文件以 GBK、无 BOM 保存；控制台切换 UTF-8 以显示中文。实际流程见 [git_sync.py:246](git_sync.py#L246)。不需要下载新依赖，优先使用工程内便携 Git，否则使用系统 Git，见 [git_sync.py:35](git_sync.py#L35)。

所有经该入口执行的操作统一追加至根目录 `GIT_SYNC_LOG.txt`，UTF-8 编码，每行一条 JSON 记录；最新记录在文件末尾。记录含带时区时间、操作编号、上传/下载/检查类型、开始及最终结果、版本说明、操作前版本、本地完整提交号、实时远程提交号、未提交文件清单及同步判断。记录机制见 [git_sync.py:91](git_sync.py#L91)。开始记录后若进程或系统异常退出，同一编号可能只有“开始”记录，应重新检查，不能据此认定成功。日志不保存密码、令牌或 Git 原始认证输出。

此日志为本机操作历史，不加入版本管理，以免每次写日志都产生新的待上传改动；依赖、缓存、训练产物继续受源码白名单排除，见 [.gitignore:1](.gitignore#L1)。网页、IDE、其他终端直接执行的 Git 操作不会自动写入此日志；后续统一使用上述入口。脚本不回填历史事件，也不后台定时同步。未来代操作也应使用此入口。

### 同步判定与文件保护

判断依据见 [git_sync.py:97](git_sync.py#L97)：只有实时查询成功、本地提交等于远程目标提交、当前处于目标分支且工作区干净，才标记“已同步”。提交相同但有未提交文件时，明确提示仍有本地改动未上传；提交不同时标记“未同步”；断网或查询失败标记“未知”，不把本机缓存的远程引用当作实时证明。检查范围为 Git 已跟踪或白名单允许的文件，忽略文件不参与判断。

上传要求填写版本说明并选择文件夹或整个仓库。命令行可重复指定 `--folder`，或使用 `--all` 明确选择全仓。命令行文件夹模式递归匹配目录。图形界面将有改动的文件按直接所在目录分组，目录条目仅匹配该层文件。移除子目录后，即使保留父目录，子目录的文件也不会进入本次提交。选定范围内处理新增、修改和删除，范围外的暂存文件保留。推送会传输提交历史，因此文件夹模式会先获取远程目标分支，并检查待推送提交是否触及范围外路径。检查逐个提交，覆盖后来被撤销的范围外改动。若范围冲突则停止；此前推送失败留下的本地提交可在范围一致时重试。全仓模式也包含待推送历史。见 [git_sync.py:175](git_sync.py#L175)。

下载要求工作区干净，仅接受快进更新；有本地修改或分支历史分叉时停止，不自动覆盖、不自动变基或创建合并提交。使用根目录 `.git_sync.lock` 防止并发操作；进程异常终止后，确认无同步操作运行再清理残留锁，见 [git_sync.py:246](git_sync.py#L246)。若最终结果为“未确认同步”，应恢复网络后重新检查；最终同步状态与操作结果需要一起阅读。

### 可调参数

| 参数 | 默认值 | 建议范围或使用约束 | 调整影响与位置 |
|---|---|---|---|
| `GIT_TIMEOUT` | 180 秒 | 60–600 秒 | 增大可容忍慢网和登录等待，但故障等待更久；减小会更早超时。[git_sync.py:31](git_sync.py#L31) |
| `QUERY_TIMEOUT` | 30 秒 | 10–120 秒 | 增大可容忍慢查询；减小更容易出现“未知”。[git_sync.py:32](git_sync.py#L32) |
| `REMOTE` / `BRANCH` | origin / main | 按实际仓库配置，保持本地分支一致 | 改变上传、下载及核验目标。[git_sync.py:33](git_sync.py#L33) |
| `LOG_PATH` | 根目录 GIT_SYNC_LOG.txt | 保持为本地忽略文件 | 改动后历史会分散到不同文件，建议保持默认。[git_sync.py:30](git_sync.py#L30) |

### 图形同步按钮、实时进度与历史记录

双击 [git_sync.bat:9](git_sync.bat#L9) 打开 Tkinter 窗口。首次扫描自动将有改动的目录加入“本次上传目录”。在中间清单选中一个或多个目录后点击“移除所选”，可通过左侧“加入所选目录”加回，也可用“浏览目录…”添加。浏览父目录时会将已扫描到有改动的各级目录分别加入。右侧按目录展示本次范围内的文件数，根目录文件列出名称，可作为一组单独添加或移除。“刷新目录清单”重新读取本地改动并保留已有选择。勾选“上传整个仓库”会使用全仓范围。填写版本说明后点击上传。见 [git_sync_gui.py:172](git_sync_gui.py#L172)、[git_sync_gui.py:200](git_sync_gui.py#L200) 和 [git_sync_gui.py:316](git_sync_gui.py#L316)。

本地目录清单从 Git 状态读取，包含暂存、未暂存和未忽略的新增文件。以 NUL 分隔记录，保留状态字段中的空格，并将重命名按旧、新路径分别计入对应目录。工作区预览以最近一次扫描为准，开始处理上传时再次读取本地状态，并在暂存前把当次目录清单写入实时进度。已有本地提交由远程基线核对流程检查。见 [git_sync.py:130](git_sync.py#L130) 和 [git_sync.py:175](git_sync.py#L175)。

点击上传后，窗口自动切到“实时进度”。后台线程即时读取 Git 标准错误流，以回车或换行拆分进度事件。Tk 主线程按 `POLL_MS=100` 毫秒取出事件，有阶段百分比时显示阶段及百分比，等待远程查询、传输数据或核验时显示阶段名称和活动进度条。阶段到达 100% 后仍需等待推送完成和远程版本核验。轮询参数可在 50–500 毫秒调整，减小会让界面更新更频繁。见 [git_sync.py:41](git_sync.py#L41)、[git_sync_gui.py:23](git_sync_gui.py#L23) 和 [git_sync_gui.py:300](git_sync_gui.py#L300)。

窗口展示最近一次有记录且版本核验一致的成功上传/下载时间、版本说明、版本号、文件新增/修改/删除清单，以及最近检查时的本地待提交文件。文件清单是操作前目标版本到操作后版本的净差异，不能表示每个中间提交的逐次编辑；历史对象不可用或操作前版本未知时会明确标注范围有限。旧日志缺少变更清单时不会补造记录，早期直接推送没有对应日志时显示暂无已记录成功传输，不代表从未上传。详情见 [git_sync_gui.py:267](git_sync_gui.py#L267)。当前进度中的认证信息进行脱敏，不写入统一历史日志。

### 手动触发与历史时间的含义

本工程此前没有配置周期性 Git 同步；原脚本只有手动上传、下载和状态检查，界面也不增加后台定时器。机械臂仿真是否运行与 Git 同步无关：用户可以在不启动仿真的情况下，由终端或同步窗口执行上传；关闭同步窗口后不会继续自动同步。保存源码只更新本地文件，不会自动提交或推送到 GitHub。

提交时间是本地创建版本的时间，远程成功上传时间以核验后的传输日志时间为准，两者可以不同。状态检查只查询版本并写入本地日志，不会上传改动，也不会改变仓库内容。若没有当时的成功上传记录，不应根据提交时间或一次状态检查推断上传发生时间。
