# arm4 运动链和场景

从 `../../start.bat` 进入 Control Arm，在模型页选择并加载。此目录自带 MuJoCo 模型和相对网格资源。

| ID | MJCF 场景和用途 |
| --- | --- |
| `arm4` | 原始七轴、关节与空间仿真、PPO/SAC 基线。末端位置为 J7 刚体原点。 [scene.xml:1](scene.xml#L1) |
| `arm4_final` | 最终 CAD 七轴。新空间控制提供指尖/夹爪参考/J7，旧 PPO 的位置来自 `gripper_reference`。 [scene_final.xml:1](scene_final.xml#L1) |
| `arm4_final_gripper` | 最终 CAD 加 J8 仿真夹爪。J8 的目标范围 ±15°，执行器最大力矩 2 N·m。双臂场景复用此模型，以左右前缀区分对象。 [scene_final_gripper.xml:1](scene_final_gripper.xml#L1) · [arm4_final_gripper.xml:115](arm4_final_gripper.xml#L115) |

J1–J7 模型范围约 ±180°、±110°、±180°、±100°、±180°、±84°、±180°，精确范围受 MJCF 关节与执行器交集约束。模型采用 2 ms 的 `implicitfast` 及独立位置伺服。旧权重按七个定位轴的原始坐标计算观测，软件用户零位由标定单独定义。实机 J8 暂为虚拟轴。查看模型实际编译出的关节和执行器可进入「模型 → 预览选中模型」。缺少网格或包括文件时，加载提示会给出具体路径。关键结构见 [arm4_final_gripper.xml:129](arm4_final_gripper.xml#L129) · [../../control_arm/model.py:43](../../control_arm/model.py#L43) · [../../README.md#平台操作](../../README.md#平台操作)。
