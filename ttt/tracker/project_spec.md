# MuJoCo + 双目视觉 + YOLO 目标三维定位仿真系统

版本：1.0 项目规格；本文定义实现要求与接口，不包含完整实现代码。

## 1. 项目目标与边界

建立机器人躯干、头部和双目相机的仿真环境。用户在左右 RGB 图像中分别框选同一目标，由两个独立 YOLO tracker 持续跟踪，利用目标框中心的视差估算目标相对于左相机及世界坐标系的位置，并与仿真真值比较。

输出面向后续机械臂抓取、视觉伺服、规划和可视化程序。当前系统提供目标位置和机械臂安装参考系，不实现机械臂模型、逆运动学、抓取姿态或控制器。目标中心位置不能单独构成完整抓取指令。

必须区分“框中心三角测量估计点”和“物体几何中心”。左右检测框中心不一定对应同一个三维物理点；遮挡、透视、非对称物体和框抖动会产生系统偏差。本方案属于定位近似，必须通过评估确定适用距离与误差，不能承诺天然恢复精确物体中心。

## 2. 最终交付与输出

- 可运行的仿真与双目监控程序，支持左右独立框选、启动、暂停、重选和清空目标。
- 每帧结构化定位消息：世界 XYZ、左相机 XYZ、距离、左右中心像素、视差、深度、检测置信度、跟踪状态、有效性、时间戳、FPS 和延迟。
- 左右臂根部相对于左相机的固定位置、单位法方向和完整参考系变换。
- 独立评估结果：逐帧轴向误差、三维误差、MAE、RMSE、最大误差、有效输出率及跟踪中断统计。
- 配置、模块接口、日志、测试、安装说明与可复现实验记录。

MuJoCo 渲染器只向视觉管线提供 RGB。禁止使用 depth、目标 body/site 位姿、目标 ID、分割真值或真值投影辅助检测、选框、匹配、重关联和定位。标定内外参、相机安装几何及安装参考系是允许的先验。Ground Truth 仅进入独立评估支路。

## 3. 系统流程

```text
场景 → 同一仿真时刻左右 RGB → 校正/统一像素坐标 → 左右独立跟踪
                                                    ↓
用户分别选框 → 建立人工目标对 → 两个框中心 → 质量检查 → 三角测量
                                                    ↓
                                           坐标变换 → 发布/显示/记录
仿真真值 ──────────────────────────────────→ 独立评估器
```

同一帧左右图必须来自同一份仿真状态：左图渲染后不推进仿真，完成右图渲染后才允许下一次 step。选框时冻结同一对图像，并在这一对图像上完成两次初始化。

## 4. 仿真场景与相机规格

仅建立固定躯干、头部、双目安装架、地面、目标和必要照明。左右臂根部只定义为安装参考坐标系或可视化标记，不添加真实胳膊、关节链和驱动器。

第一版固定头部与躯干，左右相机平行安装、同内参，右相机位于左相机光学坐标 +X 方向。基线示例 0.12 m。配置必须校验基线为正且相机朝向一致。

工程目标档位：1280×720、水平视场约 70°～90°、30 对 RGB/s；兼容档位：640×480。它们是设计目标，不是特定品牌指标，也不是未测试的性能承诺。分别报告采集、推理和完整管线 FPS，并注明硬件。

MuJoCo 支持相机视场和离屏缓冲区配置；实际可用方式以锁定版本为准。若显卡、缓冲区或版本限制导致目标规格不可用，优先采用可稳定渲染的原生 RGB 尺寸和视场，并重新生成、记录内参。不能只修改配置数字而保留旧内参。[MuJoCo XML 参考](https://mujoco.readthedocs.io/en/latest/XMLreference.html)

默认使用无畸变针孔图像。对于竖直 FOV 为 θ、方形像素的配置：fy=H/[2tan(θ/2)]，fx=fy；主点按实际渲染像素约定确定，并用已知点投影测试验证。不可混用 W/2 和 (W−1)/2 的像素约定。若版本提供显式内参则优先记录有效内参。

## 5. 坐标系与变换

单位统一：长度 m，像素 px，时间 s，角度 rad；配置 FOV 可显式使用度。

| 名称 | 定义 |
|---|---|
| W：world | 世界坐标，+Z 向上，X/Y 由场景固定定义 |
| CL：camera_left_optical | 左光心；+X 右、+Y 下、+Z 前 |
| CR：camera_right_optical | 右光心；轴方向与 CL 相同 |
| AL / AR | 左右机械臂根部安装参考系 |
| 图像 | 原点左上，u 向右、v 向下；使用校正后原分辨率像素 |

定义 T_A_B 为“将 B 系坐标变为 A 系坐标”的 4×4 齐次矩阵：p_A=R_A_B p_B+t_A_B。数组按行序列化。旋转必须满足 RᵀR=I、det(R)=1。

MuJoCo 相机朝向沿局部 −Z，局部 +Y 向上；转换到光学坐标时使用 R_M_CL=diag(1,−1,−1)，因此 T_W_CL=T_W_M T_M_CL。该约定依据 [MuJoCo 相机说明](https://mujoco.readthedocs.io/en/latest/modeling.html)，需投影测试确认。

世界位置：p_W=T_W_CL p_CL。臂根系位置：p_AL=inverse(T_CL_AL)p_CL，右侧同理。方向只乘旋转矩阵，不加平移。

世界“绝对坐标”是相对于本项目世界原点的估计值，不是直接读取的目标真值。允许使用已知相机安装位姿转换；将来头部运动时，应输入带时间戳的相机位姿，不能继续使用固定变换。

### 5.1 臂根部参考

示例值仅用于接口演示，必须按后续机器人尺寸调整：

| 根部 | CL 中位置 m | CL 中单位法方向 |
|---|---|---|
| AL | [−0.22, 0.25, −0.05] | [0, 0, 1] |
| AR | [0.22, 0.25, −0.05] | [0, 0, 1] |

这里法方向定义为安装参考系 +Z 轴，表示朝前的参考方向，不暗示实际肩部转轴。配置还必须给出 +X/+Y 或完整旋转矩阵：仅有一个 normal 不能确定完整姿态。示例可使用 R_CL_AL=R_CL_AR=I。

输出 T_CL_AL、T_CL_AR、position、normal 和 calibration_id。固定头部时这些量不变；若未来存在头部运动，应由头部与躯干关系实时更新，不能宣称相对相机仍固定。

## 6. 框选和独立跟踪

两个 tracker 各有模型包装器及独立持久状态，禁止左右帧交替送入同一 tracker 状态。可以共享只读权重的底层资源，但不得共享轨迹缓存。使用持久跟踪时需保持每侧视频序列连续。[Ultralytics 跟踪文档](https://docs.ultralytics.com/modes/track/)

标准 YOLO 检测跟踪不是“任意 ROI 初始化的通用单目标跟踪器”。选框模块应将用户 ROI 与当前检测框按 IoU、中心距离和类别匹配，锁定该侧 track_id；没有匹配检测时返回 SELECTION_FAILED，要求重新框选或提供适配目标的检测模型，不能假装框选后自然可跟踪所有物品。

左右 track_id 可不同。人工选框建立 logical_target_id 与 left_track_id/right_track_id 的对应关系。独立跟踪省去自动跨视角身份搜索，但没有消除“同一物体、对应点”的几何要求。

框中心为 u=(x1+x2)/2、v=(y1+y2)/2。推理缩放/letterbox 坐标必须还原到校正图像像素；界面缩放坐标也要反变换。左右分别更新框及置信度。

单侧丢失或身份不确定时停止发布有效三维结果；重获可采用仅基于图像的受限关联，但需有明确门限，歧义时要求人工重选。不得静默切换到附近同类别目标。

## 7. 三维估算与有效性

仅对同内参、平行且已校正的双目图使用以下公式：

```text
d = uL − uR
Z = fx B / d
X = (uL − cx) Z / fx
Y = (vL − cy) Z / fy
range = sqrt(X² + Y² + Z²)
```

f 在 Z=fB/d 中专指水平方向像素焦距 fx。Z 是光轴深度，range 是欧氏距离。非平行或不同内参的输入必须先校正并使用校正后的 K、B、像素；本版不直接将原始坐标代入简式。

有效性检查至少包含：两侧当前检测存在、身份已锁定、同帧/同步、有限数值、d>d_min、|vL−vR|≤阈值、距离范围、检测置信度门限。失败时输出 valid=false、原因码和 null 坐标，禁止零坐标、NaN 或沿用旧结果冒充当前测量。历史值如需发布，必须独立标注 last_valid 与 age。

竖直残差可发现部分异常，但不能证明两个中心是真正对应点。近似误差传播 σZ≈fx B σd/d² 只反映视差随机噪声，不覆盖框中心系统偏差。可选滤波必须同时保留 raw/filtered 字段并记录延迟；默认以 raw 结果评估。

## 8. 稳定数据契约

采用版本化 JSON；内部以 dataclass/Pydantic 表达，外部遵循同一 JSON Schema。必填键固定存在；不可用数值使用 null。更改单位、轴定义或字段语义必须升级主版本。

定位消息示例：

```json
{
  "schema_version": "1.0",
  "session_id": "run-001",
  "frame_id": 120,
  "sim_time_s": 4.0,
  "capture_monotonic_ns": 4000000000,
  "publish_monotonic_ns": 4050000000,
  "calibration_id": "rig-v1-720p",
  "logical_target_id": "target-001",
  "point_definition": "bbox_center_triangulated",
  "coordinate_frame": "camera_left_optical",
  "units": {"position": "m", "pixel": "px"},
  "left": {"track_id": 7, "bbox_xyxy_px": [600, 300, 680, 420], "center_px": [640, 360], "detection_confidence": 0.94, "state": "TRACKED"},
  "right": {"track_id": 3, "bbox_xyxy_px": [552, 300, 632, 420], "center_px": [592, 360], "detection_confidence": 0.92, "state": "TRACKED"},
  "disparity_px": 48.0,
  "vertical_residual_px": 0.0,
  "position_camera_m": [0.0, 0.0, 2.0],
  "position_world_m": [2.0, 0.0, 1.5],
  "depth_m": 2.0,
  "distance_m": 2.0,
  "confidence": {"detection_pair_min": 0.92, "localization_probability": null},
  "state": "VALID",
  "valid": true,
  "reason_codes": [],
  "performance": {"capture_pair_fps": 30.0, "pipeline_fps": 20.0, "latency_ms": 50.0}
}
```

示例使用 fx=800、B=0.12、cx=640、cy=360；世界变换将相机前方对应到世界 +X。单调时钟值是同一主机时钟域示例，不能当作 UTC；跨主机接入需另给 UTC 时间和同步机制。

检测置信度不等于三维准确率；pair_min 仅取左右检测分数较小值。未经标定不得输出虚构的定位成功概率。FPS 使用最近固定时间窗“完成帧数/墙钟耗时”，不以仿真时间或单次推理倒数替代。

状态：WAIT_SELECTION → TRACKING → VALID；异常进入 LOST、INVALID_GEOMETRY、UNSYNCED 或 ERROR。消息需同时保留各侧状态。常用原因码包括 LEFT_LOST、RIGHT_LOST、PAIR_AMBIGUOUS、LOW_DISPARITY、EPIPOLAR_REJECT、LOW_CONFIDENCE、STALE_FRAME。

静态元数据消息包含 K_left/K_right、图像尺寸、畸变、T_W_CL、T_CL_CR、T_CL_AL/T_CL_AR、normal、坐标轴说明、配置摘要与版本。calibration_id 将每帧消息关联到不可变的元数据快照。

## 9. 外部接口

本地 Python 为主接口，JSONL 为记录格式，可选 REST/WebSocket 供独立进程使用。

| 接口 | 输入 | 输出/语义 |
|---|---|---|
| LocalizationService.start(config) | 配置路径 | session_id；启动失败抛明确错误 |
| select_target(left_roi,right_roi,frame_id) | 同一帧原图 ROI | SelectionResult；成功后新建 logical_target_id |
| get_latest(max_age_ms) | 最大允许数据年龄 | 最新消息；过期返回 valid=false、STALE_FRAME |
| subscribe(callback) | 消息回调 | Subscription；回调获得不可变消息 |
| get_metadata(calibration_id) | 标定编号 | 标定与左右臂参考系 |
| clear_target() / stop() | 无 | 状态回执；stop 释放资源 |

可选 HTTP：GET /v1/health、GET /v1/metadata、GET /v1/targets/latest、POST /v1/selection、POST /v1/target/clear；WebSocket /v1/stream 输出逐帧消息。REST 无测量时返回结构化状态；参数非法返回 400，帧已过期返回 409，禁止静默改用当前帧选框。

订阅使用有界队列，慢消费者丢旧帧并累计 dropped_frames，避免阻塞仿真。保存端记录丢帧数。控制程序必须检查 valid、时间年龄、标定编号和坐标系，并自行进行抓取可达性与姿态决策。评估真值不出现在常规定位消息内。

## 10. 推荐目录与逐文件职责

```text
project/
  main.py
  requirements.in
  requirements.lock.txt
  configs/{default.yaml,tracker.yaml,evaluation.yaml}
  assets/{scene.xml,robot_torso.xml,targets.xml}
  models/README.md
  src/
    __init__.py
    config.py
    contracts.py
    simulation.py
    rgb_source.py
    calibration.py
    rectification.py
    selection.py
    yolo_tracker.py
    target_pair.py
    triangulation.py
    transforms.py
    arm_frames.py
    quality.py
    filtering.py
    pipeline.py
    service.py
    api_server.py
    ui.py
    recorder.py
    ground_truth.py
    evaluation.py
    performance.py
  tools/{evaluate.py,replay.py,check_camera.py}
  tests/{test_geometry.py,test_contracts.py,test_tracking.py,test_pipeline.py,test_evaluation.py}
  runs/
```

每个功能单独文件；__init__.py 仅导出接口，不放业务逻辑。左右 tracker 复用同一类的两个实例，不复制两份实现。

### 10.1 Python 公开接口

以下为签名规格，不要求在本文实现。模块不得隐式访问全局 MuJoCo 数据。

| 文件 | 公开接口 | 输入 → 输出 |
|---|---|---|
| main.py | main(argv)->int | 参数 → 退出码；只组装依赖 |
| config.py | load_config(path)->AppConfig | YAML → 校验配置与摘要 |
| contracts.py | StereoFrame、TrackObservation、SelectionResult、LocalizationPacket、Calibration、ArmFrame、EvaluationRecord | 数据定义、序列化、schema 校验 |
| simulation.py | Simulation.step(dt); freeze()->SceneSnapshot; close() | 仿真推进、不可变快照；不返回目标信息给 pipeline |
| rgb_source.py | StereoRGBSource.capture(snapshot)->StereoFrame | 同时刻快照 → 左右 uint8 RGB H×W×3、frame_id、时间戳 |
| calibration.py | build_calibration(config)->Calibration; validate(calibration) | 相机参数 → K、变换、尺寸、ID |
| rectification.py | Rectifier.apply(frame)->RectifiedStereoFrame | RGB 和标定 → 校正 RGB、有效像素区、有效 K；平行理想相机可恒等 |
| selection.py | Selector.bind(rois,observations,frame_id)->SelectionResult | 人工 ROI 与检测 → 两侧轨迹绑定或失败原因 |
| yolo_tracker.py | YoloTracker.update(image,frame_id)->list[TrackObservation]; reset() | 单侧图像 → bbox、class_id、track_id、confidence、当前检测标记 |
| target_pair.py | TargetPair.bind(selection); resolve(left,right)->PairObservation | 独立轨迹列表 → 已绑定目标对/丢失状态 |
| triangulation.py | triangulate(pair,calibration)->GeometryResult | 中心像素 → disparity、raw XYZ、depth、range |
| transforms.py | transform_point(T,p); rotate_direction(R,n); inverse_transform(T) | 明确源/目标坐标 → 变换值 |
| arm_frames.py | ArmFrameProvider.get(calibration)->tuple[ArmFrame,ArmFrame] | 固定配置 → 位置、方向、完整矩阵 |
| quality.py | QualityGate.check(pair,geometry,timing)->QualityResult | 观测和几何 → valid、状态、原因码 |
| filtering.py | PositionFilter.update(raw,timestamp); reset() | 有效位置 → 可选滤波结果；默认关闭 |
| pipeline.py | Pipeline.process(frame)->LocalizationPacket | RGB → 当前估计；不得依赖 ground_truth.py |
| service.py | LocalizationService | 生命周期、选框、订阅和 latest 的统一入口 |
| api_server.py | create_app(service)->Application | 服务 → 可选 REST/WS 应用 |
| ui.py | StereoUI.render(frame,packet); poll_events()->list[UIEvent] | 画面与消息 → 显示、原图 ROI、控制事件 |
| recorder.py | Recorder.write(packet); write_metadata(meta); close() | 估计及元数据 → JSONL；评估写独立文件 |
| ground_truth.py | GroundTruthProvider.sample(snapshot,target_ref)->TruthRecord | 私有仿真快照 → 目标中心与相机真值；仅评估使用 |
| evaluation.py | Evaluator.add(packet,truth); summarize()->Metrics | 同帧估计和真值 → 逐帧误差与汇总 |
| performance.py | PerformanceMeter.mark(stage,frame_id); snapshot()->PerformanceStats | 墙钟时间 → FPS、延迟、丢帧统计 |
| tools/evaluate.py | main(argv)->int | 记录/场景配置 → 汇总报告 |
| tools/replay.py | main(argv)->int | 录制 RGB、时间及标定 → 可重复视觉处理 |
| tools/check_camera.py | main(argv)->int | 标定与投影测试 → 相机校验报告 |

TrackObservation 必须区分当前检测与 tracker 预测；默认只用当前检测计算有效位置。StereoFrame 必须包含左右相同尺寸、颜色格式、frame_id、sim_time 和单调时间。所有模块通过契约对象通信，异常分为配置错误、运行错误和正常无效观测；后者返回状态而非终止进程。

## 11. 配置示例

```yaml
schema_version: '1.0'
simulation:
  scene: assets/scene.xml
  timestep_s: 0.002
  seed: 42
camera:
  requested_width: 1280
  requested_height: 720
  target_pair_fps: 30
  fallback_width: 640
  fallback_height: 480
  baseline_m: 0.12
  vertical_fov_deg: 55
  intrinsics_source: renderer_verified
  distortion: [0, 0, 0, 0, 0]
tracking:
  weights: models/target_detector.pt
  tracker_config: configs/tracker.yaml
  device: cpu
  detection_confidence_min: 0.5
  selection_iou_min: 0.3
quality:
  disparity_min_px: 2.0
  vertical_residual_max_px: 3.0
  depth_range_m: [0.3, 5.0]
  max_age_ms: 150
arms:
  left:
    position_camera_m: [-0.22, 0.25, -0.05]
    rotation_camera_from_arm: [[1,0,0],[0,1,0],[0,0,1]]
    normal_arm: [0,0,1]
  right:
    position_camera_m: [0.22, 0.25, -0.05]
    rotation_camera_from_arm: [[1,0,0],[0,1,0],[0,0,1]]
    normal_arm: [0,0,1]
output:
  directory: runs
  jsonl: true
  api_enabled: false
evaluation:
  enabled: false
  target_center_site: target_center
```

阈值是起始调试值，须由实验调整。最终有效尺寸、K、FOV、T_W_CL、T_CL_CR 和模型校验和写入运行元数据。配置来源以单一标定为准，不能让 XML、YAML 和公式各维护不同基线。若无法得到已验证内参，应启动失败，不发布伪精确坐标。

## 12. 安装与启动约定

推荐使用经验证的 Python 3.11 环境，具体支持版本在实现时验证并锁定。基础依赖：mujoco、ultralytics、torch、numpy、opencv-python、PyYAML、pydantic；测试依赖 pytest；可选接口依赖 fastapi、uvicorn。不要同时安装多个冲突的 OpenCV 发行包。GPU 环境按对应 PyTorch 官方安装方式配置。

以下命令是实现完成后的约定入口，不代表本规格已经附带可运行代码：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe tools/check_camera.py --config configs/default.yaml
.\.venv\Scripts\python.exe main.py --config configs/default.yaml
.\.venv\Scripts\python.exe main.py --config configs/default.yaml --evaluate
.\.venv\Scripts\python.exe tools/evaluate.py --run runs/run-001
.\.venv\Scripts\python.exe -m pytest tests
```

首次实现先生成并验证锁定依赖文件，记录 OS、GPU、驱动、渲染后端、包版本、模型文件与摘要。权重必须提前准备；普通预训练模型未必识别仿真物体，可换用支持类别的场景或训练对应检测器。运行前检查权重与资源路径，避免依赖运行中自动下载。

运行顺序：加载配置 → 校验资源和标定 → 创建仿真/渲染器 → 创建两个独立 tracker → 显示双目 → 冻结图像并分别选框 → 确认绑定成功 → 恢复逐帧处理 → 显示及发布估计 → 可选独立评估 → 停止并保存记录。

## 13. Ground Truth 与准确性评估

目标模型显式定义 target_center site，表示指定物体几何参考中心，不默认等于质心或 body 原点。真值记录 center_world_m，并用同帧 T_W_CL 的逆变换得到 center_camera_m。人工逻辑目标与真值目标的对应只在评估器内配置，不暴露给视觉管线。

按 session_id、frame_id 精确配对，不能用最近帧掩盖不同步。逐帧记录 raw 估计、真值、状态及误差；若滤波开启，另列滤波误差。框中心法相对于几何中心的误差包含观测点定义偏差，这是需要测量的实际局限。

令有效且成功配对的第 i 帧误差 e_i=p_est_i−p_gt_i：

```text
eX, eY, eZ：带符号轴误差
e3D_i = sqrt(eX_i² + eY_i² + eZ_i²)
MAE_axis = mean(abs(e_axis))
RMSE_axis = sqrt(mean(e_axis²))
MaxAbs_axis = max(abs(e_axis))
MAE_3D = mean(e3D)
RMSE_3D = sqrt(mean(e3D²))
Max_3D = max(e3D)
Bias_axis = mean(e_axis)
```

世界系和左相机系分别报告轴误差；刚体变换下三维欧氏误差应一致。深度误差单独报告。MAE_3D 在本文明确表示平均欧氏误差，不与三个轴 MAE 的平均值混用。

还须报告：总评估帧数、可见目标帧数、有效配对帧数、有效输出率、丢失次数/持续时间、错误关联数、P50/P95 三维误差、FPS、P95 延迟。无有效样本时指标为 null，并输出样本数 0，不能显示 0 误差。

定义两种阈值成功率：有效样本中 e3D≤τ 的比例；预先规定的可见评估帧中“有效且 e3D≤τ”的比例。后者将无效和丢失视作失败，避免只报告容易帧。分别给出 τ=1、2、5 cm 的结果，但不预先承诺达标。

实验矩阵覆盖：0.5/1/2/3/5 m、中心/边缘位置、静止/移动、不同目标尺寸与形状、遮挡、光照、背景、同类别干扰、不同分辨率/基线。每组多次固定种子运行，保存全部配置；超出共同视野的帧单独统计。检测 mAP 需要独立人工标注数据集，不能用检测置信度或三维误差冒充 mAP。

评估产物：estimates.jsonl、truth.jsonl、errors.csv、metrics.json、运行元数据和误差曲线。先验证理想几何，再评估真实框中心；两者分开，避免将检测误差误认为公式错误。

## 14. 调试与测试

| 层级 | 测试内容与验收 |
|---|---|
| 纯几何单元 | fx=800、B=0.12、d=48 应得 Z=2；偏离主点验证 X/Y 正负；零/负视差无效 |
| 坐标变换 | 单位矩阵、已知旋转/平移、逆变换回环、法方向单位长度及无平移影响 |
| 相机模块 | 已知点投影校验内参、相机朝向、左右顺序、共同视野；这些仅测试和评估使用真值 |
| 像素映射 | UI 缩放、letterbox、校正后的中心正确映射回有效图像坐标 |
| 选框与跟踪 | 无检测选框失败；左右相同数字 ID 不共享状态；目标丢失、换 ID、同类干扰不静默错绑 |
| 数据契约 | JSON schema、null、单位、版本、矩阵序列化、过期数据、无目标状态 |
| 管线集成 | 同帧双目输入、状态转换、队列背压、停止释放、固定 RGB 回放可复现 |
| 评估模块 | 人工已知误差验证 MAE/RMSE/max；空集、缺帧、无效帧分母正确 |
| 隔离检查 | 视觉模块不导入真值模块；关闭真值或替换真值记录后，视觉估计保持一致 |

几何合成测试用解析像素并采用明确数值容差；渲染投影测试按像素容差验收。端到端 YOLO 测试使用固定权重与样例 RGB，不要求不同硬件浮点输出逐位相同。

调试顺序：先看左右 RGB 与方向 → 检查像素坐标和内参 → 检查视差符号、竖直残差 → 检查轨迹绑定 → 检查相机 XYZ → 检查世界变换 → 最后运行真实目标误差评估。界面建议叠加框中心、极线、ID、置信度、d、XYZ、状态和数据年龄。

## 15. 分阶段验收

1. 场景与相机：只包含躯干/头部与安装标记，双目同步 RGB 稳定输出，内参和变换通过投影测试。
2. 跟踪交互：同帧左右独立框选，两个 tracker 独立运行；无匹配与丢失状态明确。
3. 几何与发布：解析几何测试通过；数据字段齐全，失效帧不输出伪有效位置。
4. 安装参考与外部调用：外部示例程序能订阅位置、读取完整臂根变换，并验证坐标及年龄。
5. 准确性与性能：完成实验矩阵与误差报告，公布各距离有效率、误差及硬件 FPS，据此确定抓取程序可用范围。

未来若框中心法达不到抓取所需精度，可在保持 API 的前提下增加图像关键点、轮廓对应或目标区域立体匹配；这些属于后续版本，不改变本版“独立跟踪 + 框中心视差”的基线定义。
