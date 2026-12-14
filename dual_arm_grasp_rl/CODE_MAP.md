# `dual_arm_grasp_rl` 代码地图 (`CODE_MAP.md`)

## 1. 功能修改索引

| 功能或修改需求 | 文件路径 | 类或函数 / 参数 | 可能影响的模块 |
| :--- | :--- | :--- | :--- |
| 初始姿态、方块尺寸、指垫几何与开爪角 | [scene_builder.py](scene_builder.py) | `HOME_Q`、`CUBE_HALF_SIZE`、`GRIPPER_OPEN_Q`、`build_dual_arm_grasp_model` | `dual_arm_env.py`、`studio/sim_plugin.py` |
| 课程阶段范围、预抓取偏移、IK基座与交接起步 | [dual_arm_env.py](dual_arm_env.py) | `CURRICULUM_STAGES`、`PREGRASP_Z_OFFSET`、`DualArmGraspEnv.reset/step`、`compute_ik_reach_action`、`compute_ik_retract_action`、`ik_handoff_reset` | `train.py`、`eval.py`、`interactive_demo.py` |
| 双臂独立网络结构、GAE 与 PPO 更新、权重导出 | [ppo_shared.py](ppo_shared.py) | `ActorCritic`、`DualRolloutBuffer`、`SharedPPOAgent.act_pair/update/reset_critic/snapshot_anchor/save/load` | `train.py`、`eval.py`、`studio/sim_plugin.py` |
| 训练循环、双臂平衡课程晋级与最优权重保存 | [train.py](train.py) | `parse_args`（含 `--residual-reach`、`--ik-handoff`、`--progress-reward`、`--critic-warmup-steps`、`--mix-stages`、`--train-sides`、`--kl-anchor-coef`、`--ent-coef`、`--min-logstd`）、`main` | `checkpoints/*` |
| 两阶段串联滞回评估与 3D 回放 | [eval.py](eval.py) | `main`（支持 `--reach-mode rl/ik/residual` 与 `--reach-only`）、`run_episodes` | `dual_arm_env.py`、`ppo_shared.py` |
| 交互式 Web 拖拽方块演示台 | [interactive_demo.py](interactive_demo.py) | `DemoController`、`make_handler`、`main` | `dual_arm_env.py`、`ppo_shared.py` |
| 离屏录制策略演示 MP4 视频 | [record_demo.py](record_demo.py) | `record_video`、`main` | `dual_arm_env.py`、`ppo_shared.py` |
| MuJoCo Studio 实时仿真插件与两阶段切换 | [studio/sim_plugin.py](studio/sim_plugin.py) | `NumpyActor`、`SimPlugin._load_actor/on_post_step` | `studio/launch_sidecar.py` |

## 2. 模块关系与程序职责

| 程序文件 | 职责（Brief） | 输入及来源 | 输出及去向 | 必要依赖 |
| :--- | :--- | :--- | :--- | :--- |
| [scene_builder.py](scene_builder.py) | 组装双臂、`pad_fixed/moving`、可调高度台面与自由方块 | `ttt/upper_body.xml`、`arm4_final_gripper.xml` | `(MjModel, MjData)` | `mujoco`、`numpy` |
| [dual_arm_env.py](dual_arm_env.py) | 封装 37 维观测、8 维增量控制、`reach`/`grasp`/`full` 奖励与交接隔离 | `actions` 字典与可选 `side_phases` | `(obs, rewards, done, info)` | `scene_builder`、`mujoco` |
| [ppo_shared.py](ppo_shared.py) | 左右臂独立 `ActorCritic(37->8)`、独立 `Adam` 优化器与 PPO-Clip 更新 | 37 维观测与轨迹样本 | 动作分布、`*.pt` 与 `*_actor.npz` | `torch`、`numpy` |
| [train.py](train.py) | 采集双臂轨迹、记录 `L/R` 成功率、执行双臂均达标晋级 | CLI 参数与 checkpoint | `reach/grasp_model.pt`、`best_*`、`metrics.jsonl` | `dual_arm_env`、`ppo_shared` |
| [eval.py](eval.py) | 评估单模型或两阶段滞回串联表现并支持原生窗口回放 | checkpoint 路径与 `--stage` | 控制台分臂统计与抬升高度 | `dual_arm_env`、`ppo_shared` |
| [interactive_demo.py](interactive_demo.py) | 本地 Web 交互演示台：鼠标拖拽/滑块移方块并点击开始抓取 | 鼠标投影/滑块位姿与模型选择 | 实时 MJPEG 画面与抓取状态 | `dual_arm_env`、`ppo_shared`、`cv2` |
| [record_demo.py](record_demo.py) | 离屏渲染并录制两段式 IK Reach + RL Grasp 演示视频 | checkpoint、`--stage`、`--episodes` | `videos/*.mp4` 演示视频 | `dual_arm_env`、`ppo_shared`、`cv2` |
| [studio/sim_plugin.py](studio/sim_plugin.py) | 无 PyTorch 依赖的 `NumpyActor` 实时两阶段策略推理 | `*_actor.npz` 与物理状态 | `data.ctrl` 与 UI 状态消息 | `mujoco_studio`、`numpy` |

## 3. 核心数据流（两阶段滞回串联）

```text
HOME_Q -> DualArmGraspEnv.reset(stage)
  │
  ├─► [Reach 阶段] reach_agent.act_pair(obs)
  │     ├─ side_phases[side] = "reach" (物理锁 GRIPPER_OPEN_Q=-0.22，不篡改 _prev_action[7])
  │     └─ 当 pre_dist < 0.024m 且 align > 0.90 ──► 切换 in_grasp[side] = True
  │
  └─► [Grasp&Lift 阶段] grasp_agent.act_pair(obs)
        ├─ side_phases[side] = "grasp" (进口袋前锁 gmin=-0.2618；进入后放开 act[7] 闭合抓起)
        └─ 若未接触方块且 dist > 0.080m ──► 滞回退回 Reach
```

## 4. 关键状态与参数

- **`PREGRASP_Z_OFFSET = 0.032`（m）**：定义在 [dual_arm_env.py](dual_arm_env.py#L33)，预抓取目标位于方块中心正上方 `3.2cm`。
- **`CUBE_HALF_SIZE = 0.011`（m）** 与 **`GRIPPER_OPEN_Q = -0.22`（rad）**：定义在 [scene_builder.py](scene_builder.py)，方块边长 `2.2cm`，相对最大张开内净空 `3.18cm` 留有约 `1cm` 冗余。
- **独立双臂网络**：`SharedPPOAgent.networks["left"]` 与 `["right"]` 定义在 [ppo_shared.py](ppo_shared.py)，分别拥有独立权重与 `Adam` 优化器以消除 `right_mount` 180° 旋转导致的梯度冲突。
- **双臂平衡晋级**：`train.py` 要求 `left_successes` 与 `right_successes` 各自最近 50 回合均值均 `>= promote_threshold`（默认 `0.70`）才晋级下一 Stage。
