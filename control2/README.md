# Control2 机械臂关节控制与标定

在 Windows 上双击 [start.bat:1](start.bat#L1)。菜单 **1** 打开实机关节角度控制，**2** 打开姿态映射与电机限幅，**Q** 退出。也可从 [control-arm/start.bat:129](../control-arm/start.bat#L129) 选 **7** 或 **8**。依赖使用 t88 和工作台已有的 PySide6、MuJoCo、NumPy、PyYAML、pySerial。程序从同一工程中的 `control-arm` 读取模型、网格、轨迹规划和串口驱动。默认加载 `arm4_final_gripper` 双臂，也可选择内置单臂、带已保存控制组的模型或已保存装配。使用 t88 从工程根目录运行 `python -m control2 joint --scene arm4` 或 `python -m control2 calibration --scene arm4` 可直接进入单臂。加载失败时界面显示异常，切换失败会保留原场景。[__main__.py:6](__main__.py#L6) · [scene_view.py:22](scene_view.py#L22)

## 1 实机关节角度控制

1. 选模型和左臂或右臂，刷新串口列表，选择对应 COM 后点「连接」。另一臂可单独连接。接通后顶部显示每臂的反馈和使能状态。首次只有模型初始姿态，得到匹配真实反馈后更新三维模型和实际滑块（目标滑块始终可编辑，无法发令时只暂存）。左键拖动旋转，右键拖动平移，滚轮缩放，点「重置视角」恢复。串口被占用时释放旧面板的端口，再点「重连」。[joint_app.py:233](joint_app.py#L233)
2. 支撑实体后点击「使能」。当前臂已保存姿态映射但没有有效上位机限幅时，按板端 Flash 软限位与模型行程的交集作为运动范围；已完成映射验证及上下限、余量标定时，使用上位机有效限幅与 Flash 软限位的交集。没有暂存目标时，确认使能后显示使能瞬间的实测角。拖动或按方向键提交目标，超限时取当前边界。有暂存目标时，发令条件满足后可点击「发送暂存目标」，连接、使能和恢复本身不会自动发送角度。可接续时立即换轨迹，接续无解时撤销旧轨迹并请求保持，等新鲜静止反馈后从实测角规划最新目标。跟随滞后时暂停推进，实测跟上后续行。此时改目标会先保持，再从静止实测角重新规划。所有映射轴都没有有效区间时只支持使能和目标暂存。若应答被拒绝、超时或反馈未确认，按顶部提示核对状态后重试。切臂只改变高亮和可操作对象，另一臂继续运行。切换场景前先断开两臂。[joint_control.py:357](joint_control.py#L357) · [joint_app.py:258](joint_app.py#L258)
3. 可靠支撑实体后，点击「保持后失能」并确认。当前会话仅使能时，软件等待连续静止回读，再逐轴发失能并确认回读。位置控制时先撤销目标，原版 H7 用实测电机角提交保持目标，扩展 H7 发送板端保持指令。反馈失效、设备异常或实际角越界会停止发令并尝试保持。顶部显示原因，目标仍可编辑并暂存。支撑实体后，等待原轴仍使能且恢复有效、静止、限位内反馈，点击「恢复目标控制」。程序重新请求保持并核对新鲜静止反馈，暂存目标等待手动提交。恢复条件不满足时检查顶部提示，必要时执行「保持后失能」。原版 H7 无板端运动租约，保持未确认时板卡可能继续执行上次目标。直接关闭窗口或断开后电机仍可能使能，结束操作前请先确认失能。机械制动与保持表现以台架验收为准。[joint_control.py:454](joint_control.py#L454) · [h7_link.py:110](h7_link.py#L110)

目标、实测与有效限位均用模型关节原始坐标和度数显示。原版 H7 根据 USB 序列号匹配标定，接收 `0x81`，按达妙协议发送 `0x01`、`0x10` 和 `0x02`。扩展 H7 根据 `0x84` 的板卡 ID 匹配标定，并使用受保护指令。顶部「当前臂使能」显示 Flash 回读、使能阻塞项和未标定上位机限幅提示，滑块上方分别标注「有效限位」「板端∩模型」或「模型行程」。达妙网页保存的是板端 Flash 软限位。Control2 标定页保存的上位机限幅和余量绑定到本地场景及机械臂，已保存的限幅会保留，完成标定并重连后仍优先用于位置控制。底部显示本地档案位置及修订号。内置夹爪 J8 只参与模型预览。[joint_app.py:319](joint_app.py#L319) · [joint_control.py:166](joint_control.py#L166) · [calibration_app.py:618](calibration_app.py#L618)

## 2 姿态映射与电机限幅

1. 选臂后拖动模型关节或输入模型角，蓝色连杆表示当前标定对象。左右臂保留各自编辑草稿。需要实测时点「连接只读」，界面报告等待、断开、过期、CAN 离线与故障。使用原版 H7 时，可枚举的 USB 序列号作为归档身份。若板卡只有回读且缺少身份，界面显示反馈，采集按钮保持停用。[calibration_app.py:429](calibration_app.py#L429) · [h7_link.py:189](h7_link.py#L189)
2. 支撑实体并保持静止，核对关节与电机 ID，调整模型参考角、正负方向与倍率，点击「保存姿态映射」。仿真归零把预览角设为最接近模型 0° 的允许值。映射验证时，用真实角驱动选中臂。在安全范围内每到一个吻合且静止的姿态，点击「记录对照姿态」。各映射轴的电机实测跨度达到 2° 后点击「确认验证通过」。[calibration_app.py:479](calibration_app.py#L479) · [calibration_app.py:588](calibration_app.py#L588)
3. 在限幅区手填电机原始上下限，或在稳定边界点「取当前」。模型侧安全余量使用经验证的角度，空白可保留未完成状态。点击「保存限幅」独立写入，鼠标悬停已保存轴的限幅输入可查看换算和有效区间。底部显示档案位置与修订号。保存失败显示原因并保留上一版。一个 COM 同时只能由一个程序打开，标定完释放串口，再从控制页连接以重新加载最新档案。[calibration_app.py:529](calibration_app.py#L529) · [pose_calibration.py:151](pose_calibration.py#L151)

两个程序共用原有的 `control-arm/local/pose_calibration/<场景版本哈希>.json`，已有标定可直接加载。使用 `--local 路径` 可以同时指定两者共用的另一档案根目录。每臂的映射和限幅记录设备、修订号、电机 ID、标定参考与模型范围。上位机有效限幅来自映射、实测行程、余量和 MJCF 范围，控制页再与固件 Flash 软限位求交。仿真归零影响模型预览，电机存零是独立的硬件操作。设备换装、硬件存零或反馈角语义变化后重新核对相关标定和限幅。[scene_view.py:22](scene_view.py#L22) · [pose_calibration.py:208](pose_calibration.py#L208)

| 参数 | 默认及范围 | 位置与作用 |
| --- | --- | --- |
| 串口与轮询 | 固定 921600 baud、8N1，轮询目标周期 50 ms。使能、失能、位置应答等待分别为 420、250、140 ms | `h7_link.py` 共用查询。`0x81` 采用主机年龄最多 200 ms 和固件 CAN 离线标志（原版阈值 600 ms）。`0x84` 单轴 CAN 年龄最多 150 ms、主机与 CAN 总年龄最多 200 ms、组内差最多 80 ms，板端运动租约 300 ms。[h7_link.py:21](h7_link.py#L21) · [h7.py:28](../control-arm/control_arm/backend/dm_motor_serial/h7.py#L28) |
| 映射与原始限幅 | 正向 +1，方向 ±1；倍率 1，有限正数；原始角上下限未设置，允许 ±12.5 rad 对应的 ±716.197°；模型余量未设置，填写非负度数 | 按臂和轴存 JSON。完整上下限要求下限小于上限。夹爪只做模型预览。[pose_calibration.py:37](pose_calibration.py#L37) · [pose_calibration.py:65](pose_calibration.py#L65) |
| 五次轨迹 | 模型角速度 0.35 rad/s、加速度 0.75 rad/s²、jerk 12 rad/s³。电机角速度 1.5 rad/s、加速度 3.5 rad/s²。时长 0.12–30 s | 速度、加速度按倍率换算后取较严格值。下一参考相对实测角的允许差为 0.20 rad，超过时暂停该组轨迹推进。适用于已提交目标的轴。[joint_control.py:22](joint_control.py#L22) · [trajectory.py:63](../control-arm/control_arm/trajectory.py#L63) |
| 采集与停止 | 采集和失能前静止阈值为电机角速度 ≤0.025 rad/s。标定验证跨度 ≥2 电机度。失能等待连续静止 0.20 s，使能／失能等待预算 5／3 s | 阈值用于反馈有效且身份匹配的电机。超过等待预算或轴反馈失效会停止阶段并显示状态。[h7_link.py:22](h7_link.py#L22) · [joint_control.py:24](joint_control.py#L24) |

## 数据流与实现

拟接入的一次性 XYZ 点位执行沿用本节控制链路，接口与验收定义见 [PSO 空间点位控制软件设计](PSO空间点位控制软件设计.md)。

| 功能 | 实际文件交接 |
| --- | --- |
| 场景与视口 | [start.bat:27](start.bat#L27) → [__main__.py:6](__main__.py#L6) 选控制或标定 → [scene_view.py:22](scene_view.py#L22) 调用 `control_arm/model.py`，加载 `backend/upper_body.xml` 和 `models/arm4/arm4_final_gripper.xml` → `control_arm/viewport.py` 渲染。标定页可用手动预览，控制页把真实角快照同时发给实际滑块和三维正向运动学。 |
| 通信 | [calibration_app.py:429](calibration_app.py#L429) 与 [joint_app.py:233](joint_app.py#L233) 共用 [h7_link.py:51](h7_link.py#L51) 打开 COM → [后端帧编解码:69](../control-arm/control_arm/backend/dm_motor_serial/__init__.py#L69) 处理 `AA 55` 帧头、长度及 XOR → `h7.py` 解析 `0x81` 或 `0x84`。标定页只发遥测查询，控制页额外用 `0x19/03` 读取 `0x83` Flash 限位。 |
| 使能、保持与失能 | [joint_app.py:258](joint_app.py#L258) 接收操作 → [joint_control.py:263](joint_control.py#L263) 读取已分配轴，核验身份、板端限位和静止反馈 → [h7_link.py:103](h7_link.py#L103) 发送原版 `0x01` 或扩展版 `0x2B`，匹配 `0x82`，用真实轴状态确认。仅使能时只暂存目标，失能由 [joint_control.py:454](joint_control.py#L454) 确认静止后发 `0x02`。位置控制路径的保持使用原版 `0x10` 或扩展版 `0x2C`。 |
| 姿态映射及限幅 | [calibration_app.py:479](calibration_app.py#L479) 配对模型角和电机反馈，[calibration_app.py:529](calibration_app.py#L529) 手填或采集电机限位 → [pose_calibration.py:151](pose_calibration.py#L151) 验证、换算、原子保存 → 控制页连接时重新读取。其他程序可从 [pose_calibration.py:95](pose_calibration.py#L95) 加载 JSON 并调用 `motor_to_model`、`model_to_motor`、`get_joint_limits`。 |
| 目标与反馈 | [joint_app.py:278](joint_app.py#L278) 提交最新目标，[joint_control.py:357](joint_control.py#L357) 检查有效运动范围并接续轨迹。轨迹时钟随串口应答推进，每组最多 50 ms，下一参考与实测偏差过大时保持当前参考。模型参考按有效范围裁剪，再转换为电机角并按板端范围裁剪。[joint_control.py:160](joint_control.py#L160) 核验恢复条件。目标优先显示用户暂存值，无暂存时使能确认后显示实测初始化值；后台只对允许位置控制且已手动提交目标的轴调用 [trajectory.py:63](../control-arm/control_arm/trajectory.py#L63) 计算五次轨迹，经 `pose_calibration.py` 转电机角，再由 [h7_link.py:164](h7_link.py#L164) 逐轴或按掩码写入。反馈经反向转换得到模型角快照，失效时保留上次有效模型姿态并撤销新的运动参考。 |
| 验证 | 从根目录用 t88 运行 `python -m unittest discover -s control2/tests -v`。模拟串口覆盖原版和扩展版的仅使能、位置锁定、应答失败重试、失联、失能与标定只读。回归测试核对运动中反向改目标、接续无解时保持后重规划、反馈异常时仍可编辑、恢复时不自动重发旧目标、超限裁剪、到达边界和跟随滞后。实机诊断由 [__main__.py:44](../control-arm/control_arm/backend/dm_motor_serial/__main__.py#L44) 复用串口编解码和 Flash 解码。[test_joint_control.py:208](tests/test_joint_control.py#L208) · [test_pose_calibration.py:108](tests/test_pose_calibration.py#L108) |

### 原版 H7 串口指令表

依据本机 `ttt/dm-motor-h7/main.c` 的命令分发与 `arm_control_panel.html` 的发送实现。USART1 固定 921600 baud、8N1。帧为 `AA 55 CMD LEN DATA XOR`，最大载荷 128 字节，校验为 `CMD`、`LEN` 和各载荷字节逐一异或。多字节载荷采用小端序，浮点字段为 float32。轴索引 `idx` 为电机 ID 减 1，合法范围 0–6。除查询及注明的回包外，写指令应答为 `0x82 [原命令, 结果码]`，结果码 0 为成功。[__init__.py:69](../control-arm/control_arm/backend/dm_motor_serial/__init__.py#L69)

| 命令 | 载荷 | 固件处理 |
| --- | --- | --- |
| `0x01` | `idx:u8` | 单轴使能，等 CAN 状态确认并将位置参考初始化为实测 |
| `0x02` | `idx:u8` | 单轴失能，观察 `0x81` 确认轴状态 |
| `0x03` / `0x04` | 空 | 全轴使能会先上电再逐轴使能，全轴失能逐轴发失能 |
| `0x10` | `idx:u8, 电机目标角:float32`（度） | 单轴 MIT 位置目标，仅接受已使能轴 |
| `0x11` | `idx:u8, p, v, kp, kd, torque` | 直接发送 MIT 参数，位置用 rad，速度用 rad/s，力矩用 N·m |
| `0x12` / `0x13` | `idx:u8, p, v` / `idx:u8, v` | 位置速度模式 / 速度模式，位置用 rad，速度用 rad/s |
| `0x14` | J1–J7 的 7 个目标角（度） | 向已使能轴提交批量位置 |
| `0x15` | `idx:u8, kp, kd, max_vel` | 配置柔顺参数和速度上限（rad/s），`idx=0xFF` 表示全轴 |
| `0x16` | `flags:u8, grav_scale, fb_ki, kf_r_scale, anti_rebound[, shoulder_boost]` | 修改板端控制参数，载荷 17 或 21 字节 |
| `0x17` | 时长（秒），J1–J7 的 7 个目标角（度） | 板端为已使能轴规划同步五次轨迹 |
| `0x18` | J1–J7 各一组小端 int16 下限、上限，单位 0.1° | 写入 Flash，逐轴要求在 ±360° 内且间隔大于 5° |
| `0x19/01` | 子命令 `01` | 将当前下垂姿态写入 Flash，先回 `0x83` 再回 `0x82` |
| `0x19/02` | 子命令 `02`，7 个 int8 极性，7 个浮点零偏（度） | 写入 Flash，先回 `0x83` 再回 `0x82` |
| `0x19/03` | 子命令 `03` | 读取 Flash，先回 `0x83` 再回 `0x82` |
| `0x19/04` | 子命令 `04`，臂侧 `u8`（0 未设、1 右臂、2 左臂） | 写入当前版固件的 Flash 臂侧标志，先回 `0x83` 再回 `0x82` |
| `0x20` / `0x21` | `idx:u8` | 电机存零 / 清除电机故障 |
| `0x30` | 空 | 查询七轴，回 `0x81` |
| `0x31` | `idx:u8, mode:u8` | 设置板端电机模式字段，MIT 1、位置 2、速度 3、PSI 4 |
| `0xF0` | 空 | 心跳，回 `0xF1` 空载荷 |

`0x81` 载荷为 105 字节，每轴依次为状态、角度（度）、速度（rad/s）、力矩（N·m）及两路单字节温度（°C），也会每 50 ms 主动上报。状态 0 为待机、1 为使能、15 为 CAN 离线。 `0x83` 为 64 字节，首字节 bit 0 表示已标定，bits 5:4 表示臂侧，随后为七轴极性、七轴零偏、七轴下限及七轴上限。旧板卡只用首字节 bit 0。臂侧字段用于显示，控制仍用设备身份匹配本地档案。`0x80` 在参考源码中仅定义命令字。`0x32`／`0x84` 属于工作台扩展固件。[h7.py:105](../control-arm/control_arm/backend/dm_motor_serial/h7.py#L105)

### 实机发送和应答核验

释放网页或 Control2 占用的 COM。从 `control-arm/` 使用 t88 运行 `python -m control_arm.backend.dm_motor_serial COM11 --calibration` 查看心跳、七轴反馈与 Flash。使用 `--verify-command-ack` 时，先核验原版 H7 的心跳、Flash 及七轴在线失能，再用越界索引 7 核验 `0x01` 和 `0x10` 的拒绝应答，用空载荷核验 `0x02` 的拒绝应答。每条应答匹配命令字，结束时复查七轴状态并释放端口。串口被占用、缺少回包、收到意外结果或轴未处于待机时命令返回失败。通过表示固件收到相应命令并执行参数检查，合法轴使能和目标跟踪仍需用安全姿态及已验证的标定做台架验收。[__main__.py:24](../control-arm/control_arm/backend/dm_motor_serial/__main__.py#L24)
