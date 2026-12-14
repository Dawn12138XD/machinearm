# 机械臂工程代码地图

| 功能或修改需求 | 主要位置 | 类或函数 | 可能影响的模块 |
| --- | --- | --- | --- |
| Control2 关节控制、姿态映射、限幅与 H7 | [Control2 代码地图](control2/CODE_MAP.md) | `JointWindow`、`ArmControl`、`CalibrationFile`、`H7Link` | 两种 H7、标定档案和视口 |
| 工作台场景、关节组和 TCP | [model.py](control-arm/control_arm/model.py) | `Scene` | 关节与空间页、标定模型版本 |
| 工作台控制与空间 PSO | [runtime.py](control-arm/control_arm/runtime.py)、[spatial.py](control-arm/control_arm/spatial.py) | `Runtime`、`IKJob`、`solve` | 实机和仿真控制、轨迹 |
| 共享五次轨迹 | [trajectory.py](control-arm/control_arm/trajectory.py) | `Reference`、`Quintic`、`plan` | 工作台与 Control2 的位置参考 |
| 共享串口与板端协议 | [串口包](control-arm/control_arm/backend/dm_motor_serial/__init__.py)、[h7.py](control-arm/control_arm/backend/dm_motor_serial/h7.py) | `DmMotorSerial`、`FeedbackReader`、`read_board_calibration` | 工作台、Control2、板端应答诊断 |
| 双臂任意点位抓取 RL | [dual_arm_env.py](dual_arm_grasp_rl/dual_arm_env.py)、[ppo_shared.py](dual_arm_grasp_rl/ppo_shared.py) | `DualArmGraspEnv`、`SharedPPOAgent`、`build_dual_arm_grasp_model` | 独立新模块，复用 `upper_body.xml` 与 `arm4_final_gripper.xml` |

## 模块关系

```text
control-arm/start.bat ─┬─ control_arm UI → Runtime → 空间求解／五次轨迹
                     └─ control2/start.bat → 标定页／关节页 → H7Link／ArmControl
共享模型、视口及轨迹位于 control-arm/control_arm/
Control2 标定档案位于同一 Archive 的 pose_calibration/ 子目录
```

Control2 的公开接口、数据流、关键状态与参数详见[局部代码地图](control2/CODE_MAP.md)。工作台各业务文件交接见[工作台数据流](control-arm/README.md#数据流与实现)。算法推导见[动力学、运动学与控制算法](README.md#机器人动力学运动学与控制算法)。此索引重点覆盖 Control2 与复用依赖。
