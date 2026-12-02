# Control2 机械臂关节控制与标定

在 Windows 上双击 [start.bat:1](start.bat#L1)。菜单 **1** 打开实机关节角度控制，**2** 打开姿态映射与电机限幅，**Q** 退出。也可从 [control-arm/start.bat:129](../control-arm/start.bat#L129) 选 **7** 或 **8**。依赖使用 t88 和工作台已有的 PySide6、MuJoCo、NumPy、PyYAML、pySerial。程序从同一工程中的 `control-arm` 读取模型、网格、轨迹规划和串口驱动。默认加载 `arm4_final_gripper` 双臂，也可选择内置单臂、带已保存控制组的模型或已保存装配。使用 t88 从工程根目录运行 `python -m control2 joint --scene arm4` 或 `python -m control2 calibration --scene arm4` 可直接进入单臂。加载失败时界面显示异常，切换失败会保留原场景。[__main__.py:6](__main__.py#L6) · [scene_view.py:22](scene_view.py#L22)

## 1 实机关节角度控制

1. 选模型和左臂或右臂，刷新串口列表，选择对应 COM 后点「连接」。另一臂可单独连接。接通后顶部显示每臂的反馈和使能状态。首次只有模型初始姿态，得到匹配真实反馈后更新三维模型、实际滑块和仍处于跟随状态的目标滑块。左键拖动旋转，右键拖动平移，滚轮缩放，点「重置视角」恢复。串口被占用时释放旧面板的端口，再点「重连」。[joint_app.py:229](joint_app.py#L229)
2. 使用已完成映射验证、已保存上下限与余量的档案，确认实体可靠支撑。点击「使能」后按标定电机 ID 逐轴发送，每轴要收到对应命令的应答及实际使能状态。全部确认后，可拖动目标滑块或用方向键微调。设角前目标滑块持续跟随实测，设角后该轴保留用户目标。实际滑块与目标共用同一模型角范围，反馈越界时数值仍显示真实角。若应答被拒绝、超时或反馈未确认，目标保持锁定，按顶部提示核对状态，待符合条件后重试。切臂只改变高亮和可操作对象，另一臂继续运行。切换模型场景前先断开两臂。[joint_control.py:242](joint_control.py#L242) · [joint_app.py:254](joint_app.py#L254)
3. 失能前可靠支撑实体，点击「保持后失能」并确认。软件撤销目标，先请求保持，再等待连续静止反馈，最后逐轴失能并检查回读。原版 H7 在收到有效回读时用实测电机角提交保持目标，扩展 H7 则发送板端保持指令。反馈失效、跟随偏差过大或位置越界时，软件锁定目标并尝试保持。原版 H7 无板端运动租约，保持未确认时板卡可能继续执行最后一个目标，界面会提示。关闭窗口或主动断开会尝试保持，失能须单独操作。机械制动与保持表现以台架验收为准。[joint_control.py:300](joint_control.py#L300) · [h7_link.py:110](h7_link.py#L110)

目标、实测与有效限位均用模型关节原始坐标和度数显示。原版 H7 根据 USB 序列号匹配标定，接收 `0x81`，按达妙协议发送 `0x01`、`0x10` 和 `0x02`。扩展 H7 根据 `0x84` 的板卡 ID 匹配标定，并使用受保护指令。顶部「当前臂使能」列出阻塞项，包括板卡身份、映射验证、上下限和安全余量、Flash 软限位回读、CAN 状态及实测超限。标定完成后在标定页释放 COM，从控制页重连以更新档案。内置夹爪 J8 在完整模型中显示，只参与模型预览。[joint_app.py:295](joint_app.py#L295) · [h7_link.py:51](h7_link.py#L51)

## 2 姿态映射与电机限幅

1. 选臂后拖动模型关节或输入模型角，蓝色连杆表示当前标定对象。左右臂保留各自编辑草稿。需要实测时点「连接只读」，界面报告等待、断开、过期、CAN 离线与故障。使用原版 H7 时，可枚举的 USB 序列号作为归档身份。若板卡只有回读且缺少身份，界面显示反馈，采集按钮保持停用。[calibration_app.py:429](calibration_app.py#L429) · [h7_link.py:126](h7_link.py#L126)
2. 支撑实体并保持静止，核对关节与电机 ID，调整模型参考角、正负方向与倍率，点击「保存姿态映射」。仿真归零把预览角设为最接近模型 0° 的允许值。映射验证时，用真实角驱动选中臂。在安全范围内每到一个吻合且静止的姿态，点击「记录对照姿态」。各映射轴的电机实测跨度达到 2° 后点击「确认验证通过」。[calibration_app.py:479](calibration_app.py#L479) · [calibration_app.py:588](calibration_app.py#L588)
3. 在限幅区手填电机原始上下限，或在稳定边界点「取当前」。模型侧安全余量使用经验证的角度，空白可保留未完成状态。点击「保存限幅」独立写入，鼠标悬停已保存轴的限幅输入可查看换算和有效区间。底部显示档案位置与修订号。保存失败显示原因并保留上一版。一个 COM 同时只能由一个程序打开，标定完释放串口，再从控制页连接以重新加载最新档案。[calibration_app.py:529](calibration_app.py#L529) · [pose_calibration.py:151](pose_calibration.py#L151)

两个程序共用原有的 `control-arm/local/pose_calibration/<场景版本哈希>.json`，已有标定可直接加载。使用 `--local 路径` 可以同时指定两者共用的另一档案根目录。每臂的映射和限幅记录设备、修订号、电机 ID、标定参考与模型范围。上位机有效限幅来自映射、实测行程、余量和 MJCF 范围，控制页再与固件 Flash 软限位求交。仿真归零影响模型预览，电机存零是独立的硬件操作。设备换装、硬件存零或反馈角语义变化后重新核对相关标定和限幅。[scene_view.py:22](scene_view.py#L22) · [pose_calibration.py:208](pose_calibration.py#L208)

| 参数 | 默认及范围 | 位置与作用 |
| --- | --- | --- |
| 串口与轮询 | 固定 921600 baud、8N1，轮询目标周期 50 ms。使能、失能、位置应答等待分别为 420、250、140 ms | `h7_link.py` 共用查询。`0x81` 采用主机年龄最多 200 ms 和固件 CAN 离线标志（原版阈值 600 ms）。`0x84` 单轴 CAN 年龄最多 150 ms、主机与 CAN 总年龄最多 200 ms、组内差最多 80 ms，板端运动租约 300 ms。[h7_link.py:21](h7_link.py#L21) · [h7.py:26](../control-arm/control_arm/backend/dm_motor_serial/h7.py#L26) |
| 映射与原始限幅 | 正向 +1，方向 ±1；倍率 1，有限正数；原始角上下限未设置，允许 ±12.5 rad 对应的 ±716.197°；模型余量未设置，填写非负度数 | 按臂和轴存 JSON。完整上下限要求下限小于上限。夹爪只做模型预览。[pose_calibration.py:37](pose_calibration.py#L37) · [pose_calibration.py:65](pose_calibration.py#L65) |
| 五次轨迹 | 模型角速度 0.35 rad/s、加速度 0.75 rad/s²、jerk 12 rad/s³。电机角速度 1.5 rad/s、加速度 3.5 rad/s²。时长 0.12–30 s | 速度、加速度按倍率换算后取较严格值。跟随偏差门限 0.20 rad，适用当前控制页每个已启用轴。[joint_control.py:21](joint_control.py#L21) · [trajectory.py:63](../control-arm/control_arm/trajectory.py#L63) |
| 采集与停止 | 采集和失能前静止阈值为电机角速度 ≤0.025 rad/s。标定验证跨度 ≥2 电机度。失能等待连续静止 0.20 s，使能／失能等待预算 5／3 s | 阈值用于反馈有效且身份匹配的电机。超过等待预算或轴反馈失效会停止阶段并显示状态。[h7_link.py:18](h7_link.py#L18) · [joint_control.py:23](joint_control.py#L23) |

## 数据流与实现

| 功能 | 实际文件交接 |
| --- | --- |
| 场景与视口 | [start.bat:27](start.bat#L27) → [__main__.py:6](__main__.py#L6) 选控制或标定 → [scene_view.py:22](scene_view.py#L22) 调用 `control_arm/model.py`，加载 `backend/upper_body.xml` 和 `models/arm4/arm4_final_gripper.xml` → `control_arm/viewport.py` 渲染。标定页可用手动预览，控制页把真实角快照同时发给实际滑块和三维正向运动学。 |
| 通信 | [calibration_app.py:429](calibration_app.py#L429) 与 [joint_app.py:229](joint_app.py#L229) 共用 [h7_link.py:51](h7_link.py#L51) 打开 COM → [后端帧编解码:69](../control-arm/control_arm/backend/dm_motor_serial/__init__.py#L69) 处理 `AA 55` 帧头、长度及 XOR → `h7.py` 解析 `0x81` 或 `0x84`。标定页只发遥测查询，控制页额外用 `0x19/03` 读取 `0x83` Flash 限位。 |
| 使能、保持与失能 | [joint_app.py:254](joint_app.py#L254) 接收操作 → [joint_control.py:242](joint_control.py#L242) 核验标定、限位和静止反馈 → [h7_link.py:103](h7_link.py#L103) 按协议发送，同一线程匹配 `0x82` 的原命令字与结果码。原版（本地参考 `ttt/dm-motor-h7/main.c` 与 `arm_control_panel.html`）为 `0x01` 使能、`0x10` 位置或保持、`0x02` 失能。轴索引为电机 ID 减 1，合法值 0–6，位置为小端浮点电机度。扩展版为 `0x2B` 使能、`0x2A` 位置、`0x2C` 保持、`0x02` 失能。真实轴状态经 `joint_control.py` 返回控制页。 |
| 姿态映射及限幅 | [calibration_app.py:479](calibration_app.py#L479) 配对模型角和电机反馈，[calibration_app.py:529](calibration_app.py#L529) 手填或采集电机限位 → [pose_calibration.py:151](pose_calibration.py#L151) 验证、换算、原子保存 → 控制页连接时重新读取。其他程序可从 [pose_calibration.py:95](pose_calibration.py#L95) 加载 JSON 并调用 `motor_to_model`、`model_to_motor`、`get_joint_limits`。 |
| 目标与反馈 | [joint_app.py:270](joint_app.py#L270) 发送最新目标给 [joint_control.py:262](joint_control.py#L262)。未设角的轴由真实反馈更新目标显示。后台对已手动设角的轴调用 [trajectory.py:63](../control-arm/control_arm/trajectory.py#L63) 计算五次轨迹，经 `pose_calibration.py` 转电机角，再由 [h7_link.py:163](h7_link.py#L163) 逐轴或按掩码写入。反馈经反向转换得到模型角快照，失效时保留上次有效模型姿态并撤销新的运动参考。 |
| 验证 | 从根目录用 t88 运行 `python -m unittest discover -s control2/tests -v`。模拟串口覆盖原版逐轴指令、对应应答与状态确认、拒绝后重试、失联停止发送、保持后失能、扩展协议及标定只读路径。[test_joint_control.py:188](tests/test_joint_control.py#L188) · [test_pose_calibration.py:108](tests/test_pose_calibration.py#L108) |
