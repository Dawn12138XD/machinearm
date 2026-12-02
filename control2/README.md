# Control2 机械臂关节控制与标定

在 Windows 上双击 [start.bat:1](start.bat#L1)。菜单 **1** 打开实机关节角度控制，**2** 打开姿态映射与电机限幅，**Q** 退出。也可从 [control-arm/start.bat:129](../control-arm/start.bat#L129) 选 **7** 或 **8**。依赖使用 t88 和工作台已有的 PySide6、MuJoCo、NumPy、PyYAML、pySerial。程序从同一工程中的 `control-arm` 读取模型、网格、轨迹规划和串口驱动。默认加载 `arm4_final_gripper` 双臂，也可选择内置单臂、带已保存控制组的模型或已保存装配。使用 t88 从工程根目录运行 `python -m control2 joint --scene arm4` 或 `python -m control2 calibration --scene arm4` 可直接进入单臂。加载失败时界面显示异常，切换失败会保留原场景。[__main__.py:6](__main__.py#L6) · [scene_view.py:22](scene_view.py#L22)

## 1 实机关节角度控制

1. 选模型和左臂或右臂，刷新串口列表，选择对应 COM 后点「连接」。另一臂可单独连接。接通后顶部显示每臂的反馈和使能状态。首次只有模型初始姿态，得到匹配真实反馈后更新三维模型、实际滑块和仍处于跟随状态的目标滑块。左键拖动旋转，右键拖动平移，滚轮缩放，点「重置视角」恢复。串口被占用时释放旧面板的端口，再点「重连」。[joint_app.py:229](joint_app.py#L229)
2. 使用已完成映射验证、已保存上下限与余量的档案，确认实体可靠支撑。点击「使能」，待板卡应答且可运动轴的真实状态确认后，尚未手动设角的目标滑块持续显示实测模型角。拖动某轴目标滑块或用方向键微调后，该轴转为保持用户目标，其他未设角的轴继续跟随，反馈刷新仅改变显示。各轴的目标和只读实际滑块采用同一模型角范围，反馈越界时数值仍显示真实角。切臂只改变高亮和可操作对象，另一臂继续运行并显示状态。若要切换模型场景，先断开两臂。[joint_control.py:233](joint_control.py#L233) · [joint_app.py:293](joint_app.py#L293)
3. 失能前可靠支撑实体，点击「保持后失能」并确认。软件撤销目标，先请求板端保持，再等待新鲜的连续静止反馈，然后发送逐轴失能。界面依据轴反馈确认结果。反馈超时、发现故障、跟随偏差过大或位置越界时，停止发送位置参考，尝试保持并锁定目标。硬件没有确认保持时，已发的受保护目标受板端租约约束。关闭窗口或主动断开会尝试保持，失能须单独操作。静止阈值、是否可靠保持、下坠和制动表现须用实际台架验证。[joint_control.py:301](joint_control.py#L301) · [firmware/main.c:628](../control-arm/firmware/main.c#L628) · [firmware/main.c:1057](../control-arm/firmware/main.c#L1057)

始终用模型关节原始坐标和度显示目标、实测及限位。原版 H7 的 `0x81` 可将匹配标定的角度用于只读镜像。运动使用带板卡身份和 CAN 年龄的 `0x84` 与受保护指令。顶部「当前臂使能」列出阻塞项，包括板卡身份或协议、映射验证、上下限和安全余量、板端软限位、CAN 新鲜度或实测超限。仅收到 `0x81` 时，连接状态与使能状态分别显示。需要使能时，先使用支持 `0x84` 和受保护指令的 H7 固件，再在标定页确认对应板卡身份及有效标定，释放串口后从控制页重连。内置夹爪 J8 在完整模型中显示，H7 七轴协议没有它的角度通道。[joint_app.py:340](joint_app.py#L340) · [h7_link.py:46](h7_link.py#L46)

## 2 姿态映射与电机限幅

1. 选臂后拖动模型关节或输入模型角，蓝色连杆表示当前标定对象。左右臂保留各自编辑草稿。需要实测时点「连接只读」，界面报告等待、断开、过期、CAN 离线与故障。使用原版 H7 时，可枚举的 USB 序列号作为归档身份。若板卡只有回读且缺少身份，界面显示反馈，采集按钮保持停用。[calibration_app.py:429](calibration_app.py#L429) · [h7_link.py:126](h7_link.py#L126)
2. 支撑实体并保持静止，核对关节与电机 ID，调整模型参考角、正负方向与倍率，点击「保存姿态映射」。仿真归零把预览角设为最接近模型 0° 的允许值。映射验证时，用真实角驱动选中臂。在安全范围内每到一个吻合且静止的姿态，点击「记录对照姿态」。各映射轴的电机实测跨度达到 2° 后点击「确认验证通过」。[calibration_app.py:479](calibration_app.py#L479) · [calibration_app.py:588](calibration_app.py#L588)
3. 在限幅区手填电机原始上下限，或在稳定边界点「取当前」。模型侧安全余量使用经验证的角度，空白可保留未完成状态。点击「保存限幅」独立写入，鼠标悬停已保存轴的限幅输入可查看换算和有效区间。底部显示档案位置与修订号。保存失败显示原因并保留上一版。一个 COM 同时只能由一个程序打开，标定完释放串口，再从控制页连接以重新加载最新档案。[calibration_app.py:529](calibration_app.py#L529) · [pose_calibration.py:151](pose_calibration.py#L151)

两个程序共用原有的 `control-arm/local/pose_calibration/<场景版本哈希>.json`，已有标定可直接加载。使用 `--local 路径` 可以同时指定两者共用的另一档案根目录。每臂的映射和限幅记录设备、修订号、电机 ID、标定参考与模型范围。上位机有效限幅来自映射、实测行程、余量和 MJCF 范围，控制页再与固件 Flash 软限位求交。仿真归零影响模型预览，电机存零是独立的硬件操作。设备换装、硬件存零或反馈角语义变化后重新核对相关标定和限幅。[scene_view.py:22](scene_view.py#L22) · [pose_calibration.py:208](pose_calibration.py#L208)

| 参数 | 默认及范围 | 位置与作用 |
| --- | --- | --- |
| 串口与轮询 | 921600 baud，8N1，目标周期 50 ms | `h7_link.py` 共用查询。`0x84` 单轴 CAN 年龄最多 150 ms、主机与 CAN 总年龄最多 200 ms、组内差最多 80 ms。板端运动租约 300 ms。[h7_link.py:17](h7_link.py#L17) · [h7.py:26](../control-arm/control_arm/backend/dm_motor_serial/h7.py#L26) |
| 映射与原始限幅 | 正向 +1，方向 ±1；倍率 1，有限正数；原始角上下限未设置，允许 ±12.5 rad 对应的 ±716.197°；模型余量未设置，填写非负度数 | 按臂和轴存 JSON。完整上下限要求下限小于上限。夹爪只做模型预览。[pose_calibration.py:37](pose_calibration.py#L37) · [pose_calibration.py:65](pose_calibration.py#L65) |
| 五次轨迹 | 模型角速度 0.35 rad/s、加速度 0.75 rad/s²、jerk 12 rad/s³。电机角速度 1.5 rad/s、加速度 3.5 rad/s²。时长 0.12–30 s | 速度、加速度按倍率换算后取较严格值。跟随偏差门限 0.20 rad，适用当前控制页每个已启用轴。[joint_control.py:21](joint_control.py#L21) · [trajectory.py:63](../control-arm/control_arm/trajectory.py#L63) |
| 采集与停止 | 采集和失能前静止阈值为电机角速度 ≤0.025 rad/s。标定验证跨度 ≥2 电机度。失能等待连续静止 0.20 s，使能／失能等待预算 5／3 s | 阈值用于反馈有效且身份匹配的电机。超过等待预算或轴反馈失效会停止阶段并显示状态。[h7_link.py:18](h7_link.py#L18) · [joint_control.py:23](joint_control.py#L23) |

## 数据流与实现

| 功能 | 实际文件交接 |
| --- | --- |
| 场景与视口 | [start.bat:27](start.bat#L27) → [__main__.py:6](__main__.py#L6) 选控制或标定 → [scene_view.py:22](scene_view.py#L22) 调用 `control_arm/model.py`，加载 `backend/upper_body.xml` 和 `models/arm4/arm4_final_gripper.xml` → `control_arm/viewport.py` 渲染。标定页可用手动预览，控制页把真实角快照同时发给实际滑块和三维正向运动学。 |
| 通信 | 标定和控制各自通过 [h7_link.py:46](h7_link.py#L46) 打开 COM → `backend/dm_motor_serial/__init__.py` 与 `h7.py` 复用帧解析、身份和年龄检查。控制模式额外用同一串口线程发送 `0x2B` 使能、`0x2A` 位置、`0x2C` 保持、`0x02` 失能，按 `firmware/main.c` 协议等待 ACK。标定模式只发遥测查询。 |
| 姿态映射及限幅 | [calibration_app.py:479](calibration_app.py#L479) 配对模型角和电机反馈，[calibration_app.py:529](calibration_app.py#L529) 手填或采集电机限位 → [pose_calibration.py:151](pose_calibration.py#L151) 验证、换算、原子保存 → 控制页连接时重新读取。其他程序可从 [pose_calibration.py:95](pose_calibration.py#L95) 加载 JSON 并调用 `motor_to_model`、`model_to_motor`、`get_joint_limits`。 |
| 目标与反馈 | [joint_app.py:268](joint_app.py#L268) 发送最新目标给 [joint_control.py:45](joint_control.py#L45)。未设角的轴由真实反馈更新目标显示。后台仅将已手动设角的轴纳入位置掩码，并按有效限制调用 [trajectory.py:63](../control-arm/control_arm/trajectory.py#L63) 计算五次轨迹，再经 `pose_calibration.py` 转电机角，由 `h7_link.py` 写入。反馈经反向转换得到模型角快照，失效保持上次有效姿态并撤销运动。 |
| 验证 | 从根目录用 t88 运行 `python -m unittest discover -s control2/tests -v`，模拟串口验收目标和反馈隔离、两臂独立、失效保持、保持后失能以及旧标定路径。另有用例核对未设角时双滑块同步且串口无位置指令。[test_joint_control.py:164](tests/test_joint_control.py#L164)[test_joint_control.py:28](tests/test_joint_control.py#L28) · [test_pose_calibration.py:19](tests/test_pose_calibration.py#L19) |
