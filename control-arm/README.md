# Control Arm 机械臂工作台

`control-arm` 是独立程序目录。它自带控制和训练源码、arm4 MJCF 与网格、PPO/SAC 权重、双目权重、URDF 转换器和 H7 固件构建源码。统一平台和训练工具使用新的 PySide6 界面。安装目录移动时携带整个 `control-arm`，连同需要保留的 `local` 用户档案。

## 快速开始

使用 Windows 上的 Anaconda `t88`，解释器为 `D:\software\Anaconda\envs\t88\python.exe`。缺少依赖时从本目录运行 `& 'D:\software\Anaconda\envs\t88\python.exe' -m pip install -r requirements.txt`。如需使用 GPU 训练，保留 t88 中已经安装的 CUDA 版 Torch。双击 `start.bat`。底部提示显示配置、权重、求解及串口错误。关闭新窗口返回终端，`Q` 从菜单退出。批处理使用 GBK、CRLF，退出时恢复来时的代码页。[start.bat:1](start.bat#L1) · [requirements.txt:1](requirements.txt#L1)

| 主菜单 | 打开的界面和操作 |
| --- | --- |
| **1 双臂 PSO 点位** | 在下表选择连接方式。仿真使用 `arm4_final_gripper` 双臂。 |
| **2 PPO / SAC 策略** | 选择 PPO 或 SAC 后打开 `arm4` 单臂空间页。等待权重加载提示，编辑目的点后按「开始跟踪」。仿真不打开串口。 |
| **3 双目识别** | 打开内置双臂仿真。左侧三维视口显示双目相机和黄色感知球，右侧上下排列左目和右目 RGB。框选同一个球并定位成功后，显示同帧坐标、误差、检测置信度和青色目标框。 |
| **4 实机逐关节控制与标定** | **1** 打开 `arm4` 单臂硬件页，选 COM 连接后查看板卡角和三维姿态。**2** 打开 `arm4_final_gripper` 双臂硬件页，分别连接和加载两臂档案。子菜单按 `Q` 退出。 |
| **5 独立强化学习训练** | 打开 PPO/SAC 训练工具，选择模型、设备、步数和检查点输出位置。 |
| **6 控制平台总览** | 打开纯仿真。上次保存的场景和 TCP 可恢复，启动时所有任务为待机。 |
| **7 独立姿态映射与限幅** | 打开只读标定界面，默认加载双臂夹爪。选型号、机械臂和板卡 COM，查看实测角并分别保存映射和限幅。 |

| PSO 子菜单 | 串口和输出 |
| --- | --- |
| **1 纯仿真** | 直接打开双臂空间页。输入 XYZ、对准 TCP 或拖动目标球，再按「开始跟踪」。 |
| **2 只读联通** | 输入板卡 COM，回车查找唯一匹配的 USB 设备。查询七轴状态并 Ping。终端输出角度、速度、力矩、温度及应答。收到状态后释放串口并进入仿真，打开或查询失败时显示原因。 |
| **3 实机控制** | 直接打开内置双臂硬件页。分别选择左右臂的 COM 和档案，待两侧姿态同步并确认、使能所需轴后，在空间页点「开始跟踪」提交位置参考。 |

从 `control-arm` 也可运行 `python -m control_arm --scene arm4 --mode hardware --page hardware` 进入单臂硬件页。指定 `--scene dual` 进入双臂硬件页。场景加载及连接异常显示在终端或工作台底栏，串口连接状态及电机回读在硬件页查看。[start.bat:92](start.bat#L92) · [control_arm/__main__.py:7](control_arm/__main__.py#L7)

## 平台操作

| 页面 | 操作与输出 |
| --- | --- |
| 总览 | 查看左右臂控制权、连接和运动状态。顶部可切换模式、当前操作臂以及停止全部运动。 |
| 关节 | 每轴编辑目标或使用 ±1°、±10° 和归零。滑块提交最新值并规划。实际角、参考曲线、反馈过期和越限独立显示。可固定轴、保存和加载姿态。纯仿真可开始失重示教，按轴施加外力、录制并回放。 |
| 空间 | 选择 TCP、算法、来源和表达参考系。仿真与单臂实机 PSO 可拖动目标球或编辑 XYZ。点一次「开始跟踪」后，PSO 随目标变化在线更新轨迹。停止后仍可编辑目标。PSO 显示逆解时间、迭代、残差及轨迹状态。PPO/SAC 使用与位置或位姿目标匹配的策略。 |
| 标定 | 查看当前姿态来源、达妙 H7 的下垂零偏、极性和软限位。支持 `0x84` 的已登记板卡可写入并立即核对姿态。手动标定可另行采集方向、倍率及行程。 |
| 监测 | 选择单轴指标或比较多个轴的实际角。曲线、RMSE 和 CSV/JSON 共用同一状态源。实机加速度使用速度差分。 |
| 视觉 | 拖动三维场景里的黄色感知球，在上下画面框选，查看同帧世界坐标、检测置信度和配对目标框。可暂停、清除目标、关闭相机或导出误差。 |
| 模型 | 加载单臂、T 型双臂、已导入模型或已保存的组件树。查看兼容性、关节和采样坐标，编辑控制组、组件安装和固定 TCP，保存版本包和工作空间。 |
| 算法 | 查看当前控制权、TCP，进入 PSO/PPO/SAC 配置或打开训练工具。 |
| 硬件 | 连接和查看原始电机角，已标定的内置单臂自动同步。运动操作包括保存或加载标定、确认本次零位、使能及电机存零。 |

### PSO 目标球与双目框选

1. 在「空间」页选 PSO。仿真选「手动 XYZ」或「仿真小球（真值）」。单臂实机从菜单 **4 → 1** 进入，连接设备、加载现有标定并等到姿态同步，在空间页使用「手动 XYZ／目标球」。首次同步时，尚未设置的目标取当前反馈计算出的 TCP。默认「视图」模式下双击蓝球选中，Ctrl＋右键在竖直平面拖动，另按 Shift 改在水平面拖动。勾选「使用姿态目标」后用 Ctrl＋左键旋转。切到 `XY/XZ/YZ/X/Y/Z` 时用 Ctrl＋左键沿指定平面或轴平移，Ctrl＋右键横拖绕所选轴或平面的法向旋转。拖动后在 XYZ/RPY 栏核对坐标更新。双臂实机用 XYZ 输入目标。[control_arm/pages.py:114](control_arm/pages.py#L114) · [control_arm/viewport.py:264](control_arm/viewport.py#L264) · [control_arm/runtime.py:895](control_arm/runtime.py#L895)
2. 拖球先编辑目标。实机确认零位并使能所需轴后，点击「开始跟踪」。随后连续拖球可在线更新目标。后台求新解时，机械臂沿上一条已验证轨迹运行，新轨迹通过检查后从当前参考状态接续。状态区显示残差和位置门限。替换轨迹被拒绝时，沿已验证轨迹继续并重试；首次规划被拒绝时，按状态提示调整目标并重新开始。超过几何外半径时，稳定后显示「已稳定跟踪超范围目标」及实际误差。实机反馈过期时停止跟踪，姿态重新同步后检查目标并再次点「开始跟踪」。[control_arm/runtime.py:823](control_arm/runtime.py#L823) · [control_arm/runtime.py:931](control_arm/runtime.py#L931)
3. 在「视觉」页启动仿真双目。在左侧三维视口直接对黄色感知球按住 Ctrl＋右键拖动，加 Shift 改为水平移动。右侧上图是左目、下图是右目，两幅画面等宽并保持比例，可上下滚动查看。等出现检测框，按住鼠标左键分别在两幅图圈住同一个球。第一次按下会冻结图片及其采集帧数据，匹配成功后恢复取帧。定位成功后，两图各用青色小框标出参与解算的目标，并在框旁显示该侧检测分数。误选可点「清除目标」后重新框选。需要把定位结果用于控制时，在空间页选择「仿真双目（估计）」并点「开始跟踪」。[control_arm/pages.py:1026](control_arm/pages.py#L1026) · [control_arm/viewport.py:264](control_arm/viewport.py#L264)
4. 视觉页显示同一采集帧的仿真真值和解算 XYZ，单位为 m。「差值 XYZ」取解算减真值，差值范数为三轴差的欧氏范数，显示单位为 mm。「检测置信度」显示左右目检测分数及双目最低值，单位为百分比。失效帧保留采集真值，解算、差值和置信度显示「—」。导出的 `errors.csv` 保留逐帧两组世界坐标、误差和状态，`metrics.json` 汇总有效帧误差。[control_arm/pages.py:1131](control_arm/pages.py#L1131) · [control_arm/backend/tracker/evaluation.py:10](control_arm/backend/tracker/evaluation.py#L10)

视口左键旋转视角、右键平移视角、滚轮缩放。选「视图」时使用 MuJoCo 原生透视拖动。指定世界轴或平面时，系统先按球的深度将鼠标位移换成空间位移，再保留选定方向的分量；该模式下旋转灵敏度为 0.5°/像素。旋转保持世界位置，RPY 随表达参考系刷新。顶部「停止所有运动」和 Esc 撤销控制权与待发参考。默认双臂各有七个臂关节和一条仿真夹爪轴，实机夹爪轴显示为虚拟。[control_arm/app.py:167](control_arm/app.py#L167) · [control_arm/viewport.py:370](control_arm/viewport.py#L370) · [control_arm/runtime.py:751](control_arm/runtime.py#L751)

### 达妙 H7 板卡 Flash 标定

1. 从 `control-arm/start.bat` 选 **4 → 1**，在「硬件」页选择实际 COM 并连接。工作台读取板卡 Flash 和反馈，已标定时按达妙网页的横装基座显示内置 `arm4` 的姿态。在「标定」页可重读 Flash，并查看七轴的零偏、极性和软限位。已有手动档案且希望查看板卡映射时，点击「查看板卡姿态」。该操作结束当前任务并退出本次运动标定，已保存档案可再次加载。[start.bat:92](start.bat#L92) · [control_arm/pages.py:457](control_arm/pages.py#L457)
2. 原版 H7 使用 `0x81`，可以在工作台查看角度和三维姿态。需要改板卡标定时，先断开工作台串口，在达妙网页完成标定，再关闭网页串口并重新连接。带 `0x84` 的板卡可在工作台登记后写入。先支撑实体臂，使七轴失能静止并自然下垂，点击「标定下垂零位」并确认。收到 ACK 和匹配回读后，模型按新零偏更新。选中轴并点击「翻转所选轴极性」，等待读回后手动转动该轴，对照视口中的转向。双臂按顶部所选臂分别维护 Flash，模型映射使用各臂工作台档案。[control_arm/pages.py:673](control_arm/pages.py#L673) · [firmware/main.c:790](firmware/main.c#L790)
3. 下拉框选择 J1–J7 之一，核对当前板端值，填上下限并点「写入所选轴软限位」。确认后用当前板端值补齐其余六轴，一次写入七组端点。板端使用电机角，允许 −360.0° 至 +360.0°，步长 0.1°，跨度须大于 5.0°。七轴实际角须落在拟写入的范围内。固件出厂默认 J1 至 J7 依次为 ±175°、±165°、±170°、±160°、±175°、±135°、±180°，编辑框以所选板卡回读值为起始值。设置存入当前板卡 Flash，供固件和工作台读取。[control_arm/backend/dm_motor_serial/h7.py:63](control_arm/backend/dm_motor_serial/h7.py#L63) · [firmware/main.c:770](firmware/main.c#L770) · [firmware/User/arm_kin_dyn.c:39](firmware/User/arm_kin_dyn.c#L39)
4. 写入期间当前臂停止控制并锁定使能。底栏或标定页显示反馈不足、拒绝、超时及回读不符。失败时核对接线、七轴反馈和输入，再点「读取板卡 Flash」复核后重试。若写入结果未确认，重新写入并收到匹配回读后才能确认零位，也可复位板卡后重新连接并核对持久化结果。工作台确认零位后才可恢复运动。[control_arm/hardware.py:181](control_arm/hardware.py#L181) · [control_arm/runtime.py:590](control_arm/runtime.py#L590)

### 实机连接、标定与存零

1. 工作台运动使用 `0x84` 和匹配的档案。硬件页按场景、臂和关节签名筛选设备，再按设备筛选标定。有一个匹配项时自动预选。设备档案提供 COM 提示，可刷新列表或输入实际 COM。已有标定时，连接后选择版本并点「加载」，继续第 4 步。首次绑定选「新设备／只读」连接，核对接线后点「登记当前板卡」，输入由字母、数字、点、下划线或短横线组成的 ID。连接失败或 CAN 离线时查看状态和底栏，核对串口占用、电机供电和 CAN。[control_arm/pages.py:280](control_arm/pages.py#L280) · [固件协议](firmware/README.md#串口协议)
2. 内置单臂已按达妙下垂标定时，可直接保存 H7 运动标定。手动标定时，让实体臂静止、失能并有可靠支撑。进入手动标定预览，在完整模型上调各轴至实体参考姿态，点「采集第一参考姿态」。再在已知安全范围内摆放一组不同姿态，用预览对齐后点「采集第二点／补齐各轴」。两点采集可分轴累积。已核验的方向和倍率也可手动填入，此时保存前恢复第一参考姿态。原始电机反馈始终由串口更新。[control_arm/pages.py:449](control_arm/pages.py#L449) · [control_arm/runtime.py:444](control_arm/runtime.py#L444)
3. 逐轴填电机坐标的下限、上限，或在当前已确认安全的姿态选中表格行再采集端点。填写制动余量（关节 °）后保存。软件零位可沿用现有档案的参考模型姿态和方向倍率，用新鲜静止反馈更新电机零偏。此前迁入的 JSON 放在 `local/legacy`，可由「载入旧限位与倍率」读取并重新核验零位。标定档案存放在 `local/calibrations`，设备档案在 `local/devices`。
4. 重启、重新连接或加载旧档案后，保持实体臂失能、静止并有支撑，核验装配与电机零点后点「确认本次零位」。选择单轴或所有实体轴，点「使能」，在表中核对状态 `1`。使能被拒绝时按底栏提示检查标定、反馈或限位。使能后可在关节页提交目标角或在空间页开始 PSO，双臂运动需要两侧新鲜姿态。上位机将现有板端限位换算为关节角，应用制动余量并与 MJCF 限位取交集，手动档案还使用实测电机行程。固件独立校验板端限位和电机量程。用户零位来自标定参考姿态，仿真零位由 MJCF 定义。[control_arm/runtime.py:410](control_arm/runtime.py#L410) · [control_arm/runtime.py:644](control_arm/runtime.py#L644) · [control_arm/hardware.py:63](control_arm/hardware.py#L63)
5. 「电机存零」修改选中电机自身的角度基准。确认该轴失能、静止并位于机械零点后点击。发令前记录本次板卡旧档案和原 Flash 映射失效并撤销待发参考，ACK 表示板卡已转发，结果通过电机回读核对。然后重做完整档案标定，或在内置单臂上重新采集 Flash 下垂零位。软件归零是运动命令，手动标定保存本地档案，达妙下垂标定保存板卡动力学参考零偏。[control_arm/runtime.py:411](control_arm/runtime.py#L411) · [firmware/main.c:930](firmware/main.c#L930)

实机视口上方逐臂显示姿态来源和连接状态。`0x81` 用收到的串口帧和板卡的 CAN 离线标志更新画面，`0x84` 可另外校验逐轴 CAN 年龄。部分轴失效时，视口列出失效的轴号并保留这些轴的最后有效角或初始角。硬件表的 CAN 离线轴显示「—」，连接状态恢复后自动更新角度。全部反馈失效或断开时冻结最近有效姿态。原版固件重连时会重读 Flash。运动依赖工作台已确认的设备和档案。[control_arm/app.py:407](control_arm/app.py#L407) · [control_arm/runtime.py:994](control_arm/runtime.py#L994) · [control_arm/viewport.py:101](control_arm/viewport.py#L101)

**保存 H7 运动标定。** 在内置 `arm4` 单臂上登记支持 `0x84` 的设备。核对视口姿态和板端软限位，保持七轴失能静止，在硬件页点击「保存 H7 运动标定」。按设备实测填写关节制动余量，输入框起始值 2°，范围 0.01–180°，每轴有效行程须包含参考姿态和当前角。档案保存板卡零偏、极性、1∶1 倍率与 CAD 下垂角 `[-69, -88, 0, 0, 0, 0, 0]°`，成功后按「确认本次零位」。限位从当前板卡读取，板卡零偏或极性改变后旧 H7 运动档案失效，实时姿态继续按当前 Flash 更新。手动档案可显式加载，工作台用其方向和倍率计算姿态。[control_arm/pages.py:435](control_arm/pages.py#L435) · [control_arm/runtime.py:636](control_arm/runtime.py#L636)

工作台目录下的 `python -m control_arm.backend.dm_motor_serial COM11 --calibration` 可额外只读显示板载零偏、方向和软限位，适用于达妙原固件和新固件。关节页用模型标定姿态作用户角原点。空间页用带标定的模型角做 FK 和 PSO，单臂拖球与 XYZ 输入都提交世界坐标目标。两页的目标、参考和实际角可在监测页分别查看。输出异常先停止任务，按底栏状态检查串口、反馈年龄、使能和限位，再重新开始。[control_arm/backend/dm_motor_serial/__main__.py:21](control_arm/backend/dm_motor_serial/__main__.py#L21) · [control_arm/runtime.py:731](control_arm/runtime.py#L731)

Qt 与模拟串口用例核验原版 `0x81` 即时映射、`0x84` 写入回读与实时更新、旧档案加载、离线冻结及断开重连。MuJoCo 核对下垂及非零关节姿态的 FK，跟踪测试覆盖受保护位置参考和反馈过期停机。此次 COM11 台架只读核对了板载 Flash 和 J1、J3–J6 的模型角。J2、J7 在核验时 CAN 离线，整臂姿态、Flash 写入和实体运动需继续台架验收。[tests/test_operator_flows.py:248](tests/test_operator_flows.py#L248) · [tests/test_hardware_interop.py:286](tests/test_hardware_interop.py#L286)

### 档案与训练

`local` 保存 YAML 版本档案、工作空间索引、姿态、标定失效标记、会话记录和训练检查点。模型管理的版本包包含声明的依赖和资源哈希。备份或迁移旧标定时一起保留 `local/invalidations`。工作空间从纯仿真待机启动，恢复场景、TCP、匹配的策略包、操作组及视口宽度，并预选设备和标定。设备连接、使能和任务启动均由用户操作。完整 MJCF 和 URDF 导入会打包相对资源。文件缺失、哈希冲突和被其他档案及会话记录引用的版本会显示原因。[control_arm/model.py:241](control_arm/model.py#L241) · [control_arm/records.py:63](control_arm/records.py#L63)

从本目录用 `python -m control_arm.training` 打开独立工具。在「开始训练」选择输出目录和 PPO/SAC，结束后选择 `latest_model.pt` 进行评估及导出部署包。续训显式勾选，并选择之前的运行目录。主平台空间页可加载 `local/policies` 中与模型/TCP/关节顺序匹配的策略。菜单中的随附旧权重可在纯仿真中复测。PPO 支持三个单臂 arm4 模型和位置/位姿契约，SAC 训练入口使用 `arm4` 位置契约。部署的实时速度、加速度限制会改变旧检查点的表现。当前实机空间控制使用 PSO，PPO/SAC 还需要验证 50 Hz 新鲜反馈和参考输出后才能在实机启用。[control_arm/training.py:199](control_arm/training.py#L199) · [control_arm/policy.py:27](control_arm/policy.py#L27)

### 组件树装配

1. 打开「模型 → 组件树装配」。可按「读取当前场景树」从已加载或预览的组件树开始。新草案默认含一个 `left` 机械臂组件。按「添加」输入唯一组件 ID，配置类型、模型版本和父组件，再按「刷新接口候选」。可用内置 `torso`、三种 arm4 变体以及已导入的单个模型版本。保留内置双臂入口和「双臂装配预设」单独使用。[control_arm/assembly_editor.py:17](control_arm/assembly_editor.py#L17) · [control_arm/pages.py:665](control_arm/pages.py#L665)
2. 选择父、子接口并设置相对位姿。接口写法为 `origin`、`body:名称` 或 `site:名称`，`world` 的接口固定为 `origin`。子接口绑定本组件的刚性基体，父接口可在运动连杆上。XYZ 使用 m，界面范围 ±20 m。RPY 使用固定轴 XYZ 顺序和 °，界面范围 ±360°，保存为 `wxyz` 单位四元数。新增组件默认使用 `arm4_final_gripper`、`body:base_link`、XYZ `(0, 0.75, 0.60)` 和零 RPY，调整后点击「应用组件」。可用如 `{joint2: -1.57}` 设置本组件的受控旋转关节初始角（rad），角度须在对应模型限位内。组件 TCP 可留空或选择所属臂运动链上的 `body:`／`site:`。[control_arm/assembly.py:37](control_arm/assembly.py#L37) · [control_arm/assembly.py:169](control_arm/assembly.py#L169)
3. 点击「检查并预览」。成功后视口显示候选场景，橙点标在所选组件的子安装接口。Ctrl＋左键沿所选世界轴或平面移动，Ctrl＋右键左右拖动绕轴或平面法向旋转，松开后回填相对 XYZ/RPY 并重编译草案。可勾选「显示参与规划筛查的几何体」。非法树、缺失接口、无法读取的资源、编译失败或未许可的初始穿透会在窗口底部报告。可在「允许接触」逐行填两个完整的 `组件ID/几何体名`，仅用于同一刚性父子接口。[control_arm/assembly_editor.py:214](control_arm/assembly_editor.py#L214) · [control_arm/model.py:620](control_arm/model.py#L620) · [control_arm/viewport.py:337](control_arm/viewport.py#L337)
4. 点击「另存场景」输入场景 ID。版本保存于 `local/scenes/<ID>/<版本>/manifest.yaml`，带模型版本和资源校验值。选中新版本后点击「加载场景」才应用。候选和正式场景分别使用独立数据。组件树在纯仿真中运行，安装关系在加载后固定。每只臂有独立控制权，同一场景由一个物理循环推进。删除父组件前先移除或改挂下级。实体设备映射使用相应的内置场景。[control_arm/model.py:289](control_arm/model.py#L289) · [control_arm/runtime.py:182](control_arm/runtime.py#L182)

### 自定义控制组

在「模型 → 关节与控制组配置」选中一行可在视口高亮对应关节。用「自动识别」恢复原始模型分组和轴序。为可控旋转轴输入组名，同名轴归为同组，用「上移」「下移」调整组内顺序。每轴最多属于一个组，至少保留一个非空组。组名为 1–81 个字符，以字母或数字开头，可使用点、下划线及短横线，`world` 保留。清空组名使该轴退出手动控制，物理链和初始位置伺服保留。清除「参与 PSO」使该轴只接受本组关节控制。球关节、自由关节、平移轴和缺少独立位置驱动的轴可查看。[control_arm/joint_editor.py:7](control_arm/joint_editor.py#L7) · [control_arm/model.py:91](control_arm/model.py#L91)

停止运动后点「检查并预览配置」。在底栏看到检查结果后，可「另存关节配置」，再从模型下拉框选择版本并显式加载。版本存放于 `local/models/<ID>/<版本>/manifest.yaml`，可按需要叠加固定 TCP 版本。运行时从顶部选择组，关节和空间页按该组配置显示。自定义组应用于仿真关节控制和 PSO，PPO/SAC 仍使用对应的内置单臂训练契约。[control_arm/model.py:331](control_arm/model.py#L331) · [control_arm/runtime.py:1229](control_arm/runtime.py#L1229)

### 固定 TCP 与参考系

1. 在「模型」加载或预览一个模型。停止运动后，在「固定 TCP 草案」选择控制组和本组刚体／站点锚点。输入 TCP ID、相对锚点的 XYZ（m）与固定轴 XYZ 顺序 RPY（°）。偏移默认均为 0，界面范围为 ±20 m 和 ±360°。同组同 ID 的定义在新版中更新，左右臂可使用相同 ID。[control_arm/pages.py:665](control_arm/pages.py#L665)
2. 点击「预览 TCP」，视口显示橙点和三轴。选择视口顶部的轴或平面，在橙点处 Ctrl＋左键拖动位置，Ctrl＋右键横向拖动可绕所选世界轴旋转，选择平面时绕其法向旋转。松开鼠标后，变化转换为锚点坐标并回填 XYZ/RPY。草案预览使用独立模型和数据区。[control_arm/viewport.py:337](control_arm/viewport.py#L337)
3. 如需自动选用，勾选「设为本组默认 TCP」，再点「另存模型版本」并填写模型 ID。保存后版本出现在模型下拉框，需显式点击「加载场景」才切换会话。已有版本及其原始模型不变。空间页可以切换本组已配置 TCP，切换结束当前任务并保留世界目标。新 TCP 版本在仿真中验证几何和 PSO。实机使用当前实体工具与七轴反馈已确认的模型和 TCP。[control_arm/model.py:325](control_arm/model.py#L325) · [control_arm/runtime.py:793](control_arm/runtime.py#L793)

「模型」的「运行坐标关系」显示同一采样内两个部件的相对 XYZ、`wxyz` 四元数和局部 +Z 方向。选择「取当前时刻」可把运行采样的单调时钟秒数填入输入框，再点「查历史」。也可粘贴同一会话的监测 `t_s`。缓存保留最新 512 个有效坐标样本，名义 50 Hz 下约 10.24 s。查询容差为 1 µs，超出缓存、未取样和旧会话会显示错误。「实时」恢复连续更新。列表自动包含世界系、刚体、关节锚点、站点和相机光学系。实机缺少新鲜反馈时不生成新坐标样本。切换空间页的表达参考系保留物理目标。[control_arm/model.py:157](control_arm/model.py#L157) · [control_arm/runtime.py:1117](control_arm/runtime.py#L1117)

### 兼容性与场景切换

在「模型」选版本并点击「兼容性检查」。报告按文件、模型、设备和算法显示兼容、需核验、不兼容或缺失。除文件 SHA-256 外，报告把关节映射、运动学、动力学、TCP 分别与当前场景的语义签名比较，并列出功能状态。只加载仿真时，未绑定设备和无匹配策略仍可使用该模型支持的功能。点击「加载场景」后，程序校验资源、准备候选、撤销旧控制权并释放旧设备连接。前一会话缓冲中的曲线样本保存到 `local/recordings/<会话>.json` 后，重建新会话的界面与运行状态。失败时保留旧场景和停止状态。切换期间排队的运动事件作废，进入新会话后需显式启动任务。[control_arm/compatibility.py:57](control_arm/compatibility.py#L57) · [control_arm/runtime.py:182](control_arm/runtime.py#L182) · [control_arm/runtime.py:1274](control_arm/runtime.py#L1274)

## 独立姿态映射与限幅

从本目录双击`start.bat`，选 **7**。也可用 t88 运行`python -m control_arm.calibration_app`。依赖为 PySide6、MuJoCo、NumPy、PyYAML 和 pySerial。默认使用内置双臂场景，复用`upper_body.xml`及两套`arm4_final_gripper.xml`和相应网格。模型列表还可选内置单臂、已保存的装配场景或已有明确控制组的 MJCF／转换后 URDF 模型。指定`--scene arm4`可直接打开单臂。模型或资源加载失败时显示原因，切换失败保留当前场景。串口初始关闭，关闭窗口释放串口。[start.bat:127](start.bat#L127) · [control_arm/calibration_app.py:194](control_arm/calibration_app.py#L194) · [control_arm/calibration_app.py:760](control_arm/calibration_app.py#L760) · [control_arm/backend/dual_arm_model.py:27](control_arm/backend/dual_arm_model.py#L27) · [models/arm4/arm4_final_gripper.xml:46](models/arm4/arm4_final_gripper.xml#L46)

1. 选择左臂或右臂。蓝色连杆标出当前臂，另一侧保留原姿态和编辑草稿。视口左键拖动旋转、右键拖动平移、滚轮缩放，点「重置视角」恢复。选对应 COM 后点「连接只读」。若无串口，刷新列表。若端口被占用，关闭旧网页或工作台的串口后点「重连」。若显示 CAN 离线，检查板卡的电机反馈和接线。实测字段显示等待、断开、过期、CAN 离线或故障。掉线保留上次有效角度并标注状态。[control_arm/calibration_app.py:253](control_arm/calibration_app.py#L253) · [control_arm/calibration_app.py:460](control_arm/calibration_app.py#L460) · [control_arm/calibration_app.py:663](control_arm/calibration_app.py#L663)
2. 支撑实体臂并保持静止，确认每个模型关节的电机 ID。调整滑块或输入模型角来对齐姿态，再设置正负方向及倍率。点击「保存姿态映射」捕获已分配电机的同一帧参考角。某个电机没装或本次无需参与时，可把对应行设为「未分配」。内置夹爪 J8 可预览，H7 七轴协议将它标为「未安装」。点击「仿真归零」只把预览关节设到模型范围内最接近 0° 的位置。[control_arm/calibration_app.py:489](control_arm/calibration_app.py#L489) · [control_arm/calibration_app.py:510](control_arm/calibration_app.py#L510)
3. 点「映射验证」用匹配设备的真实角更新当前臂。每到一个模型与实体一致的静止姿态，点「记录对照姿态」。各已映射轴都有 2 电机度的实测跨度后点「确认验证通过」。过期轴保持上一次有效显示，越模型范围的角度会标出。方向、倍率或参考角有误时返回编辑并重新保存。[control_arm/calibration_app.py:599](control_arm/calibration_app.py#L599) · [control_arm/calibration_app.py:619](control_arm/calibration_app.py#L619)
4. 在「独立电机限幅」手填电机坐标下限、上限，或把实体安全摆到边界后点对应的「取当前」。填写已验证的模型角安全余量，允许留空或先只存一个边界。点「保存限幅」单独更新。悬停已保存轴的限幅输入查看换算和有效范围。底栏显示修订号和 JSON 文件；写入失败时保留上一版本并显示原因。[control_arm/calibration_app.py:547](control_arm/calibration_app.py#L547) · [control_arm/calibration_app.py:560](control_arm/calibration_app.py#L560) · [control_arm/pose_calibration.py:147](control_arm/pose_calibration.py#L147)

| 参数 | 默认值、单位和范围 | 位置与作用 |
| --- | --- | --- |
| 电机 ID / 模型角 | 内置每臂 ID 1–7，夹爪未安装；预览初态来自场景，角度范围取 MJCF，滑块步进 0.1° | ID 随映射或限幅分别写入 JSON；模型角仅作用于当前臂，保存参考时记为 q0。 |
| 方向 / 倍率 | +1 / 1，方向 ±1，倍率为有限正数，无单位 | JSON 的 `direction` 和 `ratio`。倍率为电机角变化／模型角变化。 |
| 原始电机限位 / 模型余量 | 均未设置，单位为度；电机角范围为 ±12.5 rad 对应的 ±716.197°，有上下限时下限须小于上限；模型余量 ≥0 | `motor_limits`留存原始上下限与余量。匹配映射 Device ID、轴 ID 后换算到模型；人工通过验证且填写余量后求有效交集。 |
| H7 串口与遥测 | 921600 baud、8N1，轮询目标 50 ms；主机年龄门限 200 ms，0x84 的单轴 CAN 年龄上限 150 ms、同帧轴间最大差 80 ms | 原版经 0x30 查询 0x81，板端按 CAN 离线标志报告；扩展固件经 0x32 查询 0x84 并校验请求号、板卡身份与每轴 CAN 年龄。旧板卡用可枚举 USB 序列号作为档案身份。无可用身份时界面仅显示反馈。[control_arm/backend/dm_motor_serial/__init__.py:132](control_arm/backend/dm_motor_serial/__init__.py#L132) · [control_arm/backend/dm_motor_serial/h7.py:157](control_arm/backend/dm_motor_serial/h7.py#L157) |
| 采集静止阈值 / 验证跨度 | ≤0.025 rad/s / ≥2 电机度 | 分别用于参考或限幅采集，与人工映射验证的每轴观察跨度。[control_arm/calibration_feedback.py:15](control_arm/calibration_feedback.py#L15) · [control_arm/calibration_app.py:30](control_arm/calibration_app.py#L30) |

JSON 输出至`control-arm/local/pose_calibration/<场景版本哈希>.json`。每个场景文件保存全部控制组和关节，映射、限幅分别记录设备身份、修订号和电机 ID。新保存的参考姿态需重新验证，原始电机限位保持有效记录并按匹配条件重新换算。该 JSON 是上位机标定数据，板端 Flash 限位和电机硬件零点由各自固件维护。更换设备、执行电机存零或改变反馈角定义后，重新核验所有相关参考和原始限位。旧运动标定文件继续由原硬件页加载，本界面使用独立路径和结构。标定、采集与验证仅发送遥测查询。[control_arm/calibration_app.py:510](control_arm/calibration_app.py#L510) · [control_arm/pose_calibration.py:170](control_arm/pose_calibration.py#L170)

消费方可在本目录导入`control_arm.pose_calibration.CalibrationFile`，用`load(path)`读取。传入关节键（如`left_joint1`）、控制组（如`left`）及`device_id`，调用 `motor_to_model`、`model_to_motor` 或 `get_joint_limits`。角度转换使用度并返回原计算值，缺少匹配映射时抛出错误；限位查询返回原始、换算及有效范围，缺失项为 null。控制程序须自行校验设备、当前反馈、硬件限制和运动条件。[control_arm/pose_calibration.py:95](control_arm/pose_calibration.py#L95) · [control_arm/pose_calibration.py:192](control_arm/pose_calibration.py#L192)

## 数据流与实现

### 独立姿态映射与限幅

| 操作 | 文件交接、状态和反馈 |
| --- | --- |
| 加载场景、切臂和预览 | [start.bat:127](start.bat#L127) → [calibration_app.py:194](control_arm/calibration_app.py#L194) → `model.py`读取控制组和 MJCF 轴范围，`backend/dual_arm_model.py`用`backend/upper_body.xml`和`models/arm4/arm4_final_gripper.xml`装配。按场景、臂保留草稿，滑块和归零生成 qpos → [viewport.py:102](control_arm/viewport.py#L102) 用 MuJoCo 正向运动学绘制并高亮。 |
| 连板与采集 | [calibration_app.py:460](control_arm/calibration_app.py#L460) 选 COM → [calibration_feedback.py:44](control_arm/calibration_feedback.py#L44) 后台调用`backend/dm_motor_serial/__init__.py`的帧解码与`backend/dm_motor_serial/h7.py`的反馈匹配 → [calibration_app.py:663](control_arm/calibration_app.py#L663) 根据显式电机 ID 显示原始反馈或失效状态。原版报文见 [dm-motor-h7/main.c:254](../ttt/dm-motor-h7/main.c#L254)。 |
| 保存与验证映射 | [calibration_app.py:510](control_arm/calibration_app.py#L510) 采集同一静止参考帧和模型草稿 → [pose_calibration.py:147](control_arm/pose_calibration.py#L147) 写档 → [calibration_app.py:599](control_arm/calibration_app.py#L599) 读取匹配设备的已保存映射，从真实角换算模型角 → `viewport.py`渲染。人工验证确认后更新映射版本。 |
| 保存和读取限位 | [calibration_app.py:547](control_arm/calibration_app.py#L547) 手填或采集原始角 → [pose_calibration.py:204](control_arm/pose_calibration.py#L204) 校验与换算 → `records.py`原子落盘，界面显示保存结果和有效范围 → [pose_calibration.py:192](control_arm/pose_calibration.py#L192) 供其他程序查询。 |
| 验收 | [test_pose_calibration.py:16](tests/test_pose_calibration.py#L16) 覆盖双向换算、独立版本和写入失败；[test_pose_calibration.py:68](tests/test_pose_calibration.py#L68) 通过模拟 0x81 / 0x84 串口检查切臂、采集、验证、过期和重启。菜单的`start.bat --smoke-menu`选 7 可离屏验证双臂渲染与退出码。 |

公共链路由 `start.bat` 选择场景和页面，`__main__.py` 创建窗口，`app.py` 把页面事件提交给 `runtime.py` 的控制循环。每臂独立获取控制权。循环发布快照，由 `viewport.py` 绘制物理状态、`pages.py` 更新数值与反馈。下表文件相对于 `control-arm/`。[start.bat:18](start.bat#L18) · [control_arm/__main__.py:7](control_arm/__main__.py#L7) · [control_arm/app.py:84](control_arm/app.py#L84) · [control_arm/runtime.py:1248](control_arm/runtime.py#L1248)

| 功能 | 入口与输入 | 状态、处理、输出与反馈 |
| --- | --- | --- |
| 关节、归位、示教、回放 | [pages.py:49](control_arm/pages.py#L49) 关节输入和示教文件，`widgets.py` 关节行 | [runtime.py:561](control_arm/runtime.py#L561) 获取反馈与控制权，`trajectory.py` 生成受限五次参考，`model.py` 按场景筛查碰撞，仿真或 H7 反馈回到关节行。 |
| PSO 点位和位姿 | [pages.py:114](control_arm/pages.py#L114) 提交 XYZ/RPY、来源与 TCP，[viewport.py:264](control_arm/viewport.py#L264) 处理拖球 → [app.py:255](control_arm/app.py#L255) 合并最新目标 → [runtime.py:731](control_arm/runtime.py#L731) 写手动目标与球位置。单臂实机首帧有效标定反馈经 FK 初始化目标。 | [spatial.py:145](control_arm/spatial.py#L145) 封装目标和场景快照 → [dual_arm_control.py:105](control_arm/backend/dual_arm_control.py#L105) 暖启动与重试 → `backend/trajectory_controller.py` 粒子更新和 FK → [spatial.py:191](control_arm/spatial.py#L191) 用最新目标复核 → [runtime.py:931](control_arm/runtime.py#L931) 检查反馈及限位，调用 [trajectory.py:63](control_arm/trajectory.py#L63) 接续五次轨迹并筛查碰撞 → [runtime.py:1069](control_arm/runtime.py#L1069) 采样仿真参考或由 `hardware.py` 送受保护的 H7 位置参考。串口反馈经 `runtime.py` 映射回视口和空间页。[tests/test_operator_flows.py:200](tests/test_operator_flows.py#L200) 覆盖单臂实机拖球的模拟串口链路。 |
| PPO/SAC 推理与训练 | [pages.py:114](control_arm/pages.py#L114) 目标与策略包， [training.py:199](control_arm/training.py#L199) 独立训练入口 | [policy.py:117](control_arm/policy.py#L117) 校验模型、TCP 与权重 → `ppo/ppo_agent.py` 或 `sac/sac_agent.py` 的 Actor → `rl_contract.py` 观测与有界动作 → [runtime.py:999](control_arm/runtime.py#L999) 仿真参考与反馈。训练使用 `backend/ppo/train.py` 或 `backend/sac/train.py`，对应 `arm_env.py` 提供环境，`training.py` 评估和导出。 |
| 双目定位及评估 | [viewport.py:264](control_arm/viewport.py#L264) 拖黄色球 → [runtime.py:784](control_arm/runtime.py#L784) 修改场景位置，[pages.py:1026](control_arm/pages.py#L1026) 框选与导出 | [model.py:338](control_arm/model.py#L338) 加载 `upper_body.xml` 的相机外参和 `tracker/scene.xml` 的球 → [simulation.py:41](control_arm/backend/tracker/simulation.py#L41) 在主场景副数据区渲染 → [vision.py:35](control_arm/vision.py#L35) 同帧采集 → [service.py:272](control_arm/backend/tracker/service.py#L272) 输出配对检测框、置信度和经 `triangulation.py` 解算的坐标 → [pages.py:1154](control_arm/pages.py#L1154) 高亮目标框，[evaluation.py:10](control_arm/backend/tracker/evaluation.py#L10) 对比真值与导出，[runtime.py:776](control_arm/runtime.py#L776) 发布有效世界估计。 |
| 场景、仿真与实机视口 | [start.bat:92](start.bat#L92) 选择实机模型，[app.py:84](control_arm/app.py#L84) 管理场景、模式和操作臂 | [model.py:338](control_arm/model.py#L338) 装载模型和参考系，`backend/dual_arm_model.py` 组装 `upper_body.xml` 与 `models/arm4/arm4_final_gripper.xml` → [runtime.py:1069](control_arm/runtime.py#L1069) 推进仿真，或将 H7 的有效角映射到实机模型并更新 FK → [runtime.py:1117](control_arm/runtime.py#L1117) 发布姿态和来源快照 → [viewport.py:101](control_arm/viewport.py#L101) 渲染完整场景，[app.py:401](control_arm/app.py#L401) 显示逐臂同步状态。[tests/test_operator_flows.py:113](tests/test_operator_flows.py#L113) 验证两臂渲染及反馈状态。 |
| 达妙 H7 实时姿态 | [pages.py:280](control_arm/pages.py#L280) 选择 COM 并连接，[model.py:32](control_arm/model.py#L32) 为内置实机 `arm4` 加载横装基座。 | [hardware.py:231](control_arm/hardware.py#L231) 串口线程接收 `0x81` 或 `0x84` 并读取 `0x83` → [runtime.py:1024](control_arm/runtime.py#L1024) 用零偏和极性将七轴反馈写入 MuJoCo 关节坐标并计算 FK → [viewport.py:101](control_arm/viewport.py#L101) 渲染，[app.py:407](control_arm/app.py#L407) 显示同步状态。原版回包与关节几何核对见 [tests/test_hardware_interop.py:286](tests/test_hardware_interop.py#L286)。 |
| 达妙 H7 板卡标定 | [pages.py:461](control_arm/pages.py#L461) 读取 Flash、采集下垂零位、翻转极性或编辑软限位 → [runtime.py:590](control_arm/runtime.py#L590) 核验板卡与反馈。 | [h7.py:63](control_arm/backend/dm_motor_serial/h7.py#L63) 编码指令 → [hardware.py:187](control_arm/hardware.py#L187) 发送并等待 ACK → [main.c:770](firmware/main.c#L770) 处理并由 `arm_kin_dyn.c` 保存 Flash → [h7.py:102](control_arm/backend/dm_motor_serial/h7.py#L102) 校验回包 → `runtime.py` 应用板卡零偏、极性和限位，视口更新，标定页显示结果。[tests/test_operator_flows.py:64](tests/test_operator_flows.py#L64) |
| 工作台档案、使能及电机存零 | [pages.py:280](control_arm/pages.py#L280) 加载或保存运动标定，确认零位、使能或存零。标定页支持两点采样及限位记录。 | [runtime.py:491](control_arm/runtime.py#L491) 将模型姿态与实际电机角配对，[runtime.py:513](control_arm/runtime.py#L513) 校验手动档案，[runtime.py:636](control_arm/runtime.py#L636) 从板卡保存 H7 运动档案，`records.py` 写入本地版本。逐关节与 PSO 共用 [runtime.py:253](control_arm/runtime.py#L253) 的有效限位，`hardware.py` 编码位置参考，`h7.py` 解析回读，`runtime.py` 更新硬件和关节页。 |
| 模型导入、组装、分组和 TCP | [pages.py:665](control_arm/pages.py#L665) 模型页，`assembly_editor.py` 装配编辑，`joint_editor.py` 控制组 | `assembly.py` 编译组件树，`model.py` 管理 MJCF/URDF、控制组与 TCP 版本，`compatibility.py` 检查兼容性，`records.py` 写档。预览由 `viewport.py` 绘制，显式加载由 `runtime.py` 事务切换。 |
| 总览、监测、档案与导出 | [app.py:52](control_arm/app.py#L52) 总览和状态， [pages.py:593](control_arm/pages.py#L593) 曲线和导出 | [runtime.py:1148](control_arm/runtime.py#L1148) 生成快照与遥测，`widgets.py` 缓存显示数据，`records.py` 按会话保存档案与 CSV/JSON。 |

场景、模式、控制源、标定或 TCP 切换会撤销旧任务。串口发送器核对反馈年龄、身份、轴状态和指令有效期。实机超限时保留真实角度并提示，反馈丢失时保留上一有效姿态并停止发布新参考。软件停止使用板端保持，机械制动距离及掉线表现以实机测量为准。[control_arm/runtime.py:1039](control_arm/runtime.py#L1039) · [control_arm/hardware.py:159](control_arm/hardware.py#L159)

| 参数 | 默认或有效范围 | 调整作用 |
| --- | --- | --- |
| MuJoCo 物理步 / 平台策略周期 | 2 ms / 20 ms | 模型与训练契约共同确定。更改周期需要重新验证策略。 |
| 规划速度 / 加速度 / jerk | 仿真 1.2 rad/s、3 rad/s²，实机 0.35 rad/s、0.75 rad/s²，jerk 12 rad/s³ | 主机按电机坐标另限 1.5 rad/s、3.5 rad/s²，板端沿用达妙本地参考约束，基础为 2.8 rad/s 和 9.5 rad/s²。降低主机限幅可延长规划时间。 |
| 规划时长 | 0.12–30 s | 五次多项式在区间内搜索共同时间并检查解析极值。过严或差距过大时可能拒绝规划。 |
| 碰撞筛查 | 2 mm 几何距离、轨迹采样间隔上界约 0.025 rad | 使用凸近似几何筛查。小于该步幅的瞬时接触仍有可能，现场须验证。 |
| PSO 粒子 / 迭代 | 24 / 16，可调 8–80 / 4–80 | 空间页待机时按当前控制组应用，本次会话有效。增大会扩大搜索预算，异步任务有 0.30 s 协作取消预算。[control_arm/runtime.py:802](control_arm/runtime.py#L802) · [control_arm/spatial.py:28](control_arm/spatial.py#L28) |
| PSO 在线更新 | 派发间隔 0.12 s。变更中的同一目标允许复核的变化量为 30 mm、10°，请求年龄最多 0.32 s | 参数在 `spatial.py`，单位为秒、米和弧度，须为正值。间隔增大降低后台负载。旧请求复核最新目标时，位置及姿态残差仍须满足对应接受门限。大幅跳变或目标切换取消旧求解并派发最新目标。[control_arm/spatial.py:27](control_arm/spatial.py#L27) · [control_arm/runtime.py:931](control_arm/runtime.py#L931) |
| PSO 暖启动 / 搜索 | 4 步阻尼雅可比，单步上限 0.20 rad，局部扰动标准差 0.065 rad，每第 10 次重试有 50% 全局粒子 | 来自 `ttt` 双臂跟踪器，使用所选轴和有效限位。任务目标移动超过 10 mm 时重置搜索步长与重试计数。[control_arm/backend/dual_arm_control.py:33](control_arm/backend/dual_arm_control.py#L33) |
| PSO 停止搜索 / 接受 / 到达 | 2 mm / 8 mm / 10 mm，位姿接受与到达均为 5° | 接受和到达的位置门限加上 `max(点到根部距离 − 根部到 TCP 几何外半径, 0)`。到达还需关节速度不超过 0.07 rad/s 且连续驻留 0.25 s。场景碰撞、轴限位、反馈及姿态门限继续生效。[control_arm/backend/dual_arm_control.py:38](control_arm/backend/dual_arm_control.py#L38) · [control_arm/spatial.py:46](control_arm/spatial.py#L46) · [control_arm/runtime.py:1024](control_arm/runtime.py#L1024) |
| PSO 可达外半径 | 启动时按当前铰链链和所选 TCP 计算，内置双臂夹爪尖端约 0.6261 m | 根部取首关节轴靠近第二关节轴的位置。链几何拟合 `REACH_FIT_STEPS=8`（正整数）、`REACH_FIT_EPS=1 µm`（正值）用于减小外半径上界。链不满足几何推导条件时用基础门限。[control_arm/spatial.py:31](control_arm/spatial.py#L31) |
| 历史坐标 `FRAME_HISTORY_SAMPLES` / `FRAME_TIME_TOLERANCE_S` | 512 个样本 / 1 µs | 缓存建议 256–1024 个有效样本。增大可查询的时间跨度并增加内存。1 µs 用于容纳时刻文本舍入。 [control_arm/model.py:29](control_arm/model.py#L29) |
| H7 反馈新鲜度与租约 | 主机年龄最多 200 ms。`0x84` 轴 CAN 年龄最多 150 ms，组内差最多 80 ms，板端租约 300 ms。`0x81` 使用 CAN 离线标志（原固件阈值 600 ms） | `h7.py` 处理状态。`0x81` 只驱动显示。`0x84` 还参与运动检查与停止。 |
| 单臂下垂参考及安装 | J1–J7 分别为 `[-69, -88, 0, 0, 0, 0, 0]°`，关节倍率 1∶1。基座高 0.62 m，单位四元数 `(0.5, 0.5, 0.5, 0.5)` | 来自达妙网页与 CAD 基准，定义在 `hardware.py` 和 `model.py`，适用于内置 `arm4` 实机场景。实体安装变更时需重新核对。 |
| 方向、倍率、电机限位、制动余量 | ±1、正实数、在 ±12.5 rad 的等效电机角内、余量必须大于 0° | 电机限位按方向和倍率换算为模型范围。每轴需有可用交集且包含用户零位，余量按设备实测填写。 |
| 达妙 Flash 写入和回读 | 七轴静止阈值 0.025 rad/s，写入 ACK 等待 3 s，独立读取等待 0.14 s，下垂角回读偏差最多 2 电机° | 静止阈值在 `hardware.py`，时间和比对阈值在 `backend/dm_motor_serial/h7.py`，用于板卡维护。板端默认方向为 +1、零偏为 0°、未标定。限位范围与默认值见[板卡标定](#达妙-h7-板卡-flash-标定)。 |
| 双目相机和感知球 | 1280×720，基线 0.12 m，球半径 0.13 m，初始球心 `(1.58, -0.09, 0.61) m` | 相机位置来自机身 MJCF。球半径须与几何模型和球心修正一致，黄色球的分类配置为 32 和 49。分辨率由配置决定并须在渲染缓冲范围内。[control_arm/backend/upper_body.xml:27](control_arm/backend/upper_body.xml#L27) · [control_arm/backend/tracker/scene.xml:4](control_arm/backend/tracker/scene.xml#L4) · [control_arm/backend/tracker/default.yaml:2](control_arm/backend/tracker/default.yaml#L2) |
| 双目发布年龄 / 框选缓存 `SELECTION_CACHE_SIZE` | 350 ms / 8 帧 | 年龄门限为正值，决定过期坐标何时失效。缓存保留活动视觉会话的显示帧检测框，用于两侧配对。[control_arm/backend/tracker/default.yaml:25](control_arm/backend/tracker/default.yaml#L25) · [control_arm/backend/tracker/service.py:29](control_arm/backend/tracker/service.py#L29) |

参数及路径见 [control_arm/runtime.py:29](control_arm/runtime.py#L29) · [control_arm/spatial.py:22](control_arm/spatial.py#L22) · [control_arm/trajectory.py:12](control_arm/trajectory.py#L12) · [control_arm/backend/tracker/default.yaml:25](control_arm/backend/tracker/default.yaml#L25) · [根工程算法专章](../README.md#机器人动力学运动学与控制算法)。

在本目录用 t88 运行 `python -m unittest discover -s tests -v`。Qt 用例覆盖单臂实机界面和双臂仿真的拖球跟踪、双目上下排列、冻结配对及黄色球独立拖动。同帧评估用例核对共享场景坐标、误差范数和 CSV。PSO 用例覆盖接续连续性、范围外跟踪、碰撞拒绝和停止丢弃旧请求。串口用例通过模拟链路验证反馈与失效分支。[tests/test_operator_flows.py:200](tests/test_operator_flows.py#L200) · [tests/test_control_arm.py:838](tests/test_control_arm.py#L838) · [tests/test_hardware_interop.py:103](tests/test_hardware_interop.py#L103)
