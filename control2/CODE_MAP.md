# Control2 代码地图

## 功能修改索引

| 功能或修改需求            | 文件路径                                                                                                                                 | 类、函数或参数                                                                           | 可能影响的模块          |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------- | ---------------- |
| 菜单、直接启动、场景选项       | [start.bat](start.bat)、[__main__.py](__main__.py)、[scene_view.py](scene_view.py)                                                     | `main`、`DEFAULT_SCENE`、`scene_choices`、`load_scene`                               | 两个页面、现有档案选择      |
| 连接、目标滑块与暂存         | [joint_app.py](joint_app.py)                                                                                                         | `JointWindow.toggle_link`、`submit`、`send_drafts`、`refresh_status`                 | 两臂控制独立性、目标与实测显示  |
| 使能、限幅、改目标和故障恢复     | [joint_control.py](joint_control.py)                                                                                                 | `ArmControl.process`、`_read_limits`、`_move`、`_resume_ready`、`_start_stop`         | 轨迹、反馈门限、保持及失能    |
| 映射采集、对照姿态及限位保存     | [calibration_app.py](calibration_app.py)                                                                                             | `save_mapping`、`record_pose`、`confirm_verification`、`capture_limit`、`save_limits` | 只读串口与本地档案        |
| 档案格式、角度换算、有效范围     | [pose_calibration.py](pose_calibration.py)                                                                                           | `CalibrationFile`、`Mapping`、`MotorLimits`、`_limits`                               | 旧档案读写、映射、运行时限位   |
| COM、H7 协议、应答和反馈有效性 | [h7_link.py](h7_link.py)、[H7 共享驱动](../control-arm/control_arm/backend/dm_motor_serial/h7.py)                                         | `H7Link`、`H7Commands`、`capture`、`FeedbackReader`                                  | 原版／扩展 H7、只读和实机路径 |
| 三维模型及真实姿态          | [scene_view.py](scene_view.py)、[model.py](../control-arm/control_arm/model.py)、[viewport.py](../control-arm/control_arm/viewport.py) | `load_scene`、`preview`、`CalibrationViewport`                                      | 模型关节索引、归档哈希、两页视口 |
| PSO 空间点位、拖球与 XYZ | [spatial_app.py](spatial_app.py) | `PointViewport`、`SpatialPage.start`、`submit_result`、`check_arrival` | H7 反馈、MuJoCo 仿真、PSO 和五次轨迹 |
| 下垂归位 | [joint_app.py](joint_app.py)、[spatial_app.py](spatial_app.py) | `JointWindow.return_home`、`SpatialPage.return_home`、`launch`、`at_home` | 场景 Home、关节限位、碰撞检查和五次轨迹 |
| 模式切换与仿真跟踪 | [joint_app.py](joint_app.py)、[simulation.py](simulation.py) | `JointWindow.change_mode`、`Simulation.submit`、`step`、`hold` | 串口生命周期、物理状态、反馈时间 |

## 模块职责

| 文件                                         | 职责                     | 输入与来源                          | 输出去向                           | 必要依赖                                                  |
| ------------------------------------------ | ---------------------- | ------------------------------ | ------------------------------ | ----------------------------------------------------- |
| [`__main__.py`](__main__.py)               | 分发关节控制与标定              | `joint`、`calibration` 或 `spatial`，余下参数透传 | 对应窗口入口的退出码                     | Windows 菜单或 Python 命令行                                |
| [scene_view.py](scene_view.py)             | 加载场景和档案，提供姿态视图         | 场景名、`Archive`、完整 MuJoCo `qpos` | `Scene`、`CalibrationFile`、渲染输入 | 工作台 `model.py`、`records.py`、`viewport.py`             |
| [joint_app.py](joint_app.py)               | 管理独立臂连接、鼠标目标和展示        | 模型度、选臂与 COM、`ArmSnapshot`      | 使能／恢复／失能请求、最新目标、真实姿态           | PySide6、`H7Link`、`ArmControl`                         |
| [joint_control.py](joint_control.py)       | 每臂运动状态机与限位执行           | 标定、Flash、反馈、目标模型度              | 状态快照、逐周期电机度参考                  | `pose_calibration.py`、共享 `trajectory.py`、`h7_link.py` |
| [calibration_app.py](calibration_app.py)   | 标定预览、只读采集与独立保存         | 模型参考度、电机反馈度、方向、倍率、上下限          | 档案映射和限幅、验证状态、预览                | PySide6、`scene_view.py`、`h7_link.py`                  |
| [pose_calibration.py](pose_calibration.py) | 校验、计算并原子写入标定数据         | 场景轴定义、设备 ID、两类标定行              | JSON、角度转换及本地限幅                 | `records.py`、PySide6 文件锁                              |
| [h7_link.py](h7_link.py)                   | 每 COM 一个后台线程，查询反馈并处理指令 | `Port`、可选运动控制器、板卡帧             | `Read`、反馈样本、应答或故障              | pySerial、共享 `DmMotorSerial` 和 H7 解码器                  |
| [simulation.py](simulation.py) | 纯仿真位置跟踪 | 模型、限幅、模型弧度 | 物理步进后的 `qpos`、`qvel`、`data.time` | `Scene.set_control`、`Scene.compensate`、MuJoCo |

## 主要接口

| 接口及位置 | 作用 | 输入 | 输出或副作用 |
| --- | --- | --- | --- |
| [`load_scene(name, archive)`](scene_view.py#L22) | 构造当前使用的模型及归档对象 | 场景名、`Archive` | `(Scene, CalibrationFile)` |
| [`H7Link(port, motion=None)`](h7_link.py#L51) | 启动该端口后台轮询 | `Port`，控制页传 `ArmControl` | 更新 `read`，带运动控制器时调用其 `process` |
| [`H7Link.close(self)`](h7_link.py#L61) | 停止线程并释放串口 | 当前连接 | 保持结果说明或 `None`，不发失能指令 |
| [`capture(read, motors, now, *, still=False)`](h7_link.py#L189) | 核对设备身份和采样条件 | `Read`、电机 ID、单调秒数、静止要求 | 按电机 ID 索引的反馈角字典，单位为电机度，失败抛出异常 |
| [`ArmControl.request(self, action)`](joint_control.py#L104) | 排队使能、失能或恢复 | `"enable"`、`"disable"`、`"resume"` | 提交意图，条件不满足时报错 |
| [`ArmControl.target(self, key, value)`](joint_control.py#L173) | 提交单轴最新目标 | 关节键、模型角度 | 有效时裁剪并放入邮箱，等待后台消费 |
| [`ArmControl.check_spatial_ready(self, keys, snapshot)`](joint_control.py#L115) | 空间任务发令预检 | 模型轴键、状态快照 | 可启动时返回，否则抛出具体原因 |
| [`ArmControl.spatial_target(self, values, snapshot, collision)`](joint_control.py#L147) | 入队完整空间目标并占用发令权 | 模型度目标字典、状态快照、接收模型弧度的碰撞回调 | 复核当前发令状态和目标，通过后入队 |
| [`ArmControl.process(self, wire, sample, identity)`](joint_control.py#L339) | 消费意图与反馈、推进状态机 | H7 命令对象、反馈样本、设备身份 | 更新 `snapshot`，按状态发送硬件指令 |
| [`Simulation.submit(self, axes, angles, collision)`](simulation.py#L53) | 从仿真实际状态规划 | 控制轴、弧度目标、碰撞回调 | 接受合格五次轨迹或报错 |
| [`Simulation.step(self, seconds)`](simulation.py#L72) | 推进物理子步 | 模拟秒数 | 更新实际位置、速度和仿真时间 |
| [`CalibrationFile.load(cls, path)`](pose_calibration.py#L95) | 离线加载现有档案 | JSON 路径 | `CalibrationFile` |
| [`CalibrationFile.save(self, arm, kind, device, rows)`](pose_calibration.py#L151) | 更新一个臂的一个分区 | 臂键、`mapping` 或 `limits`、设备身份、关节到电机 ID 和记录的映射 | 保存 JSON、更新内存分区 |
| [标定换算与查询](pose_calibration.py#L196) | `motor_to_model(self, arm, joint, motor_deg, *, device_id)`、`model_to_motor(self, arm, joint, model_deg, *, device_id)`、`get_joint_limits(self, arm, joint, *, device_id)` | 臂键、关节键、设备身份、换算所需输入角 | 换算角度或本地限幅字典，详见[标定档案](标定模块.md) |

## 核心数据流

| 功能 | 实际交接与失败反馈 |
| --- | --- |
| 启动与模型 | `start.bat` → `__main__.py` → 两个窗口的 `main` → `scene_view.load_scene` → 工作台 `Scene` 和 `CalibrationFile.for_scene`。模型或档案不匹配显示异常。 |
| 姿态映射、验证、限幅 | `calibration_app.py` 的 `AxisDraft` 与 `ArmDraft` + `h7_link.capture` → `save_mapping`／`record_pose`／`save_limits` → `CalibrationFile.save`。无有效反馈、绑定冲突或写入失败时显示原因。 |
| 手动运动 | `JointWindow.submit` → 每臂暂存值 → `ArmControl.target` → `_move` 调用共享 `trajectory.plan` → 模型弧度采样、换算电机度 → `H7Commands.reference` → 应答推进轨迹时钟。跟随滞后时固定当前参考，改目标时可先保持再从实测重规划。 |
| 实际角回读 | `H7Link._run` → `Read` 和反馈样本 → `ArmControl.process` 反算模型度 → `ArmSnapshot.joints` → `JointWindow.view` 写入 `qpos`，同时刷新实际滑块和状态。过期时保留上次显示角。 |
| 停止与恢复 | `JointWindow.request` → `ArmControl.process` → `_start_stop`／`_disable` 或重新核验保持和静止反馈；故障由 `_fault` 撤销运动目标并尝试保持。界面仍可暂存，恢复后手动发送。 |

## 关键状态与参数

| 状态 | 所有者及使用方式 |
| --- | --- |
| `Connection.drafts` | 关节窗口持有每臂最近编辑角；标定窗口的 `ArmDraft` 则持有未保存的映射和限幅，两套草稿用途独立。 |
| `H7Link.read` | 串口线程发布当前连接及样本。原版按 USB 身份匹配，扩展版按板卡 ID 匹配。年龄、离线或故障可使样本失效。 |
| `ArmControl._pending`、`targets`、`curve_time` | UI 写单轴最新目标，轮询线程消费并推进五次曲线。控制状态改变时撤销旧指令，UI 读不可变的 `ArmSnapshot`。 |
| `CalibrationFile.arms` | 从 JSON 加载，按设备、臂及分区保存。控制页重连时重读。 |

| 参数与定义 | 当前值／单位 | 调整影响 |
| --- | --- | --- |
| [串口轮询与应答](h7_link.py#L21) | 50 ms 目标周期，原版逐轴和扩展使能等待 420 ms，失能 250 ms，位置应答 140 ms | 影响反馈和参考节拍；过短会增加超时 |
| [反馈有效性](../control-arm/control_arm/backend/dm_motor_serial/h7.py#L28) | 主机年龄上限 200 ms，扩展单轴 CAN 年龄 150 ms、组内差 80 ms，主机与 CAN 总年龄 200 ms | 限定采集、发令和恢复使用的样本 |
| [轨迹、跟随及停机](joint_control.py#L23) | 0.35 rad/s、0.75 rad/s²、12 rad/s³，跟随门限 0.20 rad；使能 5 s、停止／恢复 3 s，停止持续静止 0.20 s | 速度和加速度还受倍率及[电机上限](../control-arm/control_arm/hardware.py#L30) 1.5 rad/s、3.5 rad/s² 约束；[规划时长](../control-arm/control_arm/trajectory.py#L13)为 0.12–30 s |
| [静止阈值](h7_link.py#L22)与[验证跨度](calibration_app.py#L29) | 静止阈值 0.025 电机 rad/s，验证跨度至少 2 电机度 | 影响取样、验证及保持后失能判定 |
| [映射与原始限幅](pose_calibration.py#L37) | 新轴默认正向、倍率 1。原始上下限及模型余量初始为空 | 方向只能为 ±1，倍率为有限正数，端点在 ±12.5 rad 对应的 ±716.197° 内，余量为非负模型度 |

回归入口为 `python -B -m unittest discover -s control2/tests -v`，涵盖[关节与两种 H7](tests/test_joint_control.py)及[标定和归档](tests/test_pose_calibration.py)。协议详情见 [H7 串口协议](H7_PROTOCOL.md)。[PSO 设计](PSO空间点位控制软件设计_双模式完整版.md) 定义空间执行的操作和验收口径。

## 空间点位数据流

`SpatialPage.start` 将 XYZ、TCP、有效限位和实测 `qpos` 锁存为 `IKJob`，共享 [`spatial.solve`](../control-arm/control_arm/spatial.py) 在工作线程求解。PSO 候选残差超门槛时，在同一时间预算内继续用已有阻尼雅可比算法局部修正，仅保留误差判据改善的候选。Qt 线程复核后通过 `ArmControl.spatial_target(values, snapshot, collision)` 提交模型度。H7 线程经五次规划和碰撞检查发送参考，界面按反馈确认到位。

`SpatialPage.return_home()` 从 `Scene.default_q` 读取所选臂的参与轴目标，检查有效限位后直接进入空间任务的碰撞复核和轨迹执行。归位期间忽略目标球移动，以各参与轴实际角距目标不超过 1° 并持续停稳作为到位条件。

`SpatialPage.start()` 调用 `ArmControl.check_spatial_ready(keys, snapshot)` 做提前提示。最终 `ArmControl.spatial_target(values, snapshot, collision)` 在锁内使用同一套发令规则复核，再校验目标角并入队。预检不预留执行权。`ArmSnapshot.position_keys` 按轨迹顺序记录具备有效限位的轴，页面使用同一份快照的 `joints[key].bounds` 构造求解限位和校验任务环境。

主动停止时，`SpatialPage.stop()` 调用 `ArmControl.hold()`。串口线程撤销目标与轨迹，收妥保持应答后复用 `resume` 等待有效、范围内且静止的新反馈，然后回到 `active`。执行中的安全异常调用 `hold(fault=True)`，进入 `locked`。求解未提交或规划拒绝时，页面结束任务，已入队但被规划拒绝的目标通过 `release_spatial()` 解除空间占用。

串口线程在同一把锁内取走主动停止意图并进入 `hold`，保持确认期间两种目标接口均拒绝提交。空间发令预检也拒绝启动新任务；关节页的草稿要由用户重新明确提交。


仿真模式下，`SpatialPage.update_simulation(seconds)` 推进 `Simulation.step(seconds)`。合格的 PSO 结果经 `Simulation.submit(axes, angles, collision)` 生成五次曲线，`Scene.set_control` 将参考写入位置执行器，`Scene.compensate` 在每个物理步进前施加补偿。实际姿态、TCP 误差及连续停稳时间来自仿真 `MjData`。停止由 `Simulation.hold()` 撤销曲线并保持当前姿态。 [仿真回归](tests/test_spatial_simulation.py) 覆盖实际追踪、停止与模式隔离。

仿真跟踪的目标更新由 `SpatialPage.update_simulation` 消费，复用 `TARGET_STEP` 与 `ReachSphere.excess`。拖动期间，已完成的邻近目标解只有通过最新 XYZ 复核才可接续，同时提交最新目标求解。新解接续当前五次参考的 q/v/a，停止或失败保持当前姿态。仿真点位速度、加速度及 jerk 在 [simulation.py](simulation.py) 定义。

实机 PSO 在 `SpatialPage.launch` 基于锁存的实测姿态计算 `ReachSphere.excess`，`submit_result` 和 `check_arrival` 分别在原 8 mm 和 10 mm 门槛上加该超出距离。下垂归位继续按参与轴角度判断到位。

实机默认双臂场景可显式声明另一臂未安装。`SpatialPage.start` 锁存缺席控制组，`validated` 和 `checked_result` 仅排除该组的反馈要求与碰撞几何，当前臂和机架的检查继续生效。
