# `dual_arm_grasp_rl` 实验与演进日志 (`EXPERIMENT_LOG.md`)

> 本日志记录每次实质性算法改进的时间戳、核心病灶诊断（“验尸”归因）、算法改动、优缺点复盘及当前最优资产。

---

## 2026-12-11 — 迭代 1~2：物理有界 IK 基座 vs. IK Base + Residual PPO (Reach)

- **因为什么（核心病灶）**：
  原纯 PPO `Reach`（`best_reach_model.pt`，200 万步）在大范围随机位姿下探索效率随工作空间体积指数下降，`Stage 1 / 2` 单阶段到达率仅 `10% / 0%~5%`，直接锁死全流程端到端上限（`Stage 2` 双臂 `0.0%`）。
- **提出了什么**：
  提出并对比两种依托几何运动学（IK）的 `Reach` 路线：**1A 纯物理有界雅可比 IK** 与 **IK Base + 轻量 Residual PPO（*ResiP* 残差微调范式）**。
- **改变了什么（算法与实现）**：
  - 在 [`dual_arm_env.py`](dual_arm_env.py) 实现 `compute_ik_reach_action`：构造“高空防撞两段式航点 + 阻尼最小二乘雅可比伪逆 $J^T(JJ^T + \lambda I)^{-1}e$ + `HOME_Q` 零空间回中投影 $(I - J^\dagger J)(q_{\text{home}} - q)$”，并按 `MAX_DELTA_Q=0.05 rad` 等比例限幅；
  - 在 [`dual_arm_env.py`](dual_arm_env.py) 与 [`train.py`](train.py) 实现冻结 IK 基座叠加 $\pm 0.25$ 限幅残差网络（`actor_logstd=-2.0` 起步）的 `Residual PPO` 训练（150,000 步）。
- **让什么部分得以提升与复盘**：
  - **做得好的**：彻底打破 `Stage 1/2` 探索死锁——`1A 纯 IK` 零训练步数即达到 `Stage 0/1/2` 单 Reach **`100%/95%/75%`（左）与 `100%/100%/100%`（右）**；`Residual PPO` 仅 `831` 步进 `Stage 1`、`3,277` 步进 `Stage 2`（训练峰值 `92.0%`），并在 `Stage 0` 端到端小幅推高至 `55.0% / 90.0% / 50.0%`。
  - **做得坏的 / 局限**：`Residual PPO (Reach)` 因不感知下游 `Grasp` 反馈，`Stage 2` 确定性 Reach 与纯 IK 持平；且 `1A 纯 IK` 接 `best_grasp_model.pt` 时，右臂 `Stage 2` 端到端从单测 `95%` 掉至 `55%`（左臂 `15%`）。

---

## 2026-12-11 — 迭代 3：方法 B — 真实 1A IK 交接分布上的 `Grasp` 微调

- **因为什么（核心病灶）**：
  `Grasp` 原先在瞬移 `_move_to_pregrasp` + 人为抖动的静态分布上训练，与 `1A IK` 真实闭环走到触发线时的末端边缘姿态及关节残余速度 `qvel` 存在明显的跨阶段分布偏移（*SCaR* 指出的 Inter-skill Distribution Shift）。
- **提出了什么**：
  保持 `Reach` 为冻结的 `1A 纯 IK`（不再夹带中间微调网络），直接让原有 `Grasp` 网络在 `1A IK` 真实走到交接条件后的终态分布上做低学习率局部微调（`lr=5e-5`，150,000 步至 `2,300,000` 步）。
- **改变了什么（算法与实现）**：
  - 在 [`dual_arm_env.py`](dual_arm_env.py) 新增 `ik_handoff_reset`：`phase="grasp"` 重置时物理执行 `compute_ik_reach_actions()` 直至触发交接条件并完整保留物理 `qvel` 与 `_prev_action`；
  - 在 [`train.py`](train.py) 新增 `--ik-handoff` 并在课程晋级时清零 `best_success`。
- **让什么部分得以提升与“验尸”归因**：
  - **做得好的**：**`Stage 2` 端到端大幅突破**——`handoff_best_grasp_model.pt` 让左臂从 `15.0%` 升至 `40.0%`（`handoff_grasp_model.pt` 达 **`45.0%`**，Stage 1 达 **`50.0%`**），右臂升至 `60.0%`，**`Stage 2` 双臂同时成功率从 `10.0%` 翻了 3 倍达到 `30.0%`**。
  - **做得坏的 / 原因**：仅在 `Stage 2` 采样导致右臂 `Stage 1` 出现轻微遗忘（`80% -> 60%`）。
  - **“验尸”诊断（20 回合 `Stage 2` 失败归因）**：
    - 左臂（`8/20`）：`ik_fail=3, drop=0, pinch_no_lift=2, hover=7`（`avg_max_lift=0.057m`）；
    - 右臂（`12/20`）：`ik_fail=0, drop=0, pinch_no_lift=0, hover=8`（`avg_max_lift=0.148m`）。
    - **核心病灶**：`drop=0` 且右臂 `ik_fail=0`——机械臂几乎从未撞飞方块，也几乎都能稳稳送到；**真正杀手是 `hover`（左 `7/12`、右 `8/8` 占失败 `100%`）**——策略停在口袋附近白嫖 `r_center` / `r_align` / `r_grip` 静态累加分直到 200 步超时！

---

## 2026-12-11 — 迭代 4：单调过程打分 $S(s) \in [0, 1]$ + 严格 PBRS 实验

- **因为什么（核心病灶）**：
  直击“验尸”暴露的 `hover` 刷分病灶（旧奖励下悬停在方块旁每步可白嫖约 `+3.2` 分，导致不敢闭合抬升）以及 `vf` 价值损失高达 `3000~7000` 的回报尺度方差问题。
- **提出了什么**：
  引入 **单调过程进展打分函数 $S(s) \in [0, 1]$ + 严格 PBRS（$35\cdot(\gamma S(s') - S(s))$）**（对齐 *Robo-Dopamine / VLM-PBRS* 思路），使原地悬停时因为 $\gamma = 0.99 < 1$ 而严格扣分，强制推动夹持与抬升。
- **改变了什么（算法与实现）**：
  - 在 [`dual_arm_env.py`](dual_arm_env.py) 新增 `_compute_progress_score`（口袋对准 `0.35` → 包络捏持 `0.25` → 垂直抬升 `0.40`）与 `progress_reward` 开关，替换原先静态累加稠密分项；
  - 在 [`train.py`](train.py) 新增 `--progress-reward`，从 `handoff_best_grasp_model.pt` 续训 `150,000` 步至 `2,422,000` 步。
- **让什么部分得以提升与“验尸”复盘**：
  - **做得好的**：`vf` 价值损失从 `3000~7000` 暴降两个数量级至 **`17.6 ~ 40.9`**；训练期右臂窗口峰值飙升至 **`84%`**；确定性评估右臂平均最大抬升从 `0.148m` 提高到 **`0.170m`**。
  - **做得坏的与翻车原因（`Stage 2` 二次验尸：`left=0/20 (hover=11, pinch_no_lift=6, ik_fail=3), right=10/20 (hover=7, pinch_no_lift=3)`）**：
    - 从 `handoff_best_grasp_model.pt`（旧奖励 `~500` 分）直接切换到 PBRS 奖励（`~15` 分）时，**未先冻结 Actor 热身 Critic**，导致前 `10,000` 步旧 Critic 的 `4911` 巨大误差产生 `pg=+0.1148` 剧烈冲击，瞬间冲垮了左臂原本学会的确定性策略均值；后半程日志中左臂回升到的 `30%` 主要依赖采样探索噪声（`ent=0.65~0.83`）碰巧触发，去掉噪声做确定性评估时均值尚未恢复。
  - **当前保留的最优可用资产**：
    - 端到端综合最优：`1A 纯 IK` + [`handoff_best_grasp_model.pt`](checkpoints/handoff_best_grasp_model.pt)（`Stage 2` 双臂 `30.0%`、左 `40.0%`、右 `60.0%`）；
    - 左臂单臂最强：[`handoff_grasp_model.pt`](checkpoints/handoff_grasp_model.pt)（左臂 `Stage 1: 50.0%`, `Stage 2: 45.0%`）。

---

## 2026-12-11 — 迭代 5（第 1 步合并）：独立左右臂最优权重合并 (`handoff_merged_best.pt`)

- **因为什么（核心病灶）**：
  方法 B 仅在 `Stage 2` 采样微调后，左臂在 `Stage 1/2` 端到端大幅升至 `50%/45%`，但右臂在 `Stage 1` 出现轻微遗忘（`80% -> 60%`）；由于 `SharedPPOAgent` 左右臂网络完全独立，无需额外训练即可消除单边遗忘。
- **提出了什么**：
  将跨阶段最强左臂（`handoff_grasp_model.pt`）与 `Stage 0/1` 最强右臂（`best_grasp_model.pt`）独立拼接合并，并对 `Stage 0/1/2` 进行同种子确定性对比验证。
- **改变了什么（算法与实现）**：
  提取 `handoff_grasp_model.pt` 的 `networks["left"]` 与 `best_grasp_model.pt` 的 `networks["right"]` 合并导出为 [`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)（含 `_actor.npz`）。
- **让什么部分得以提升与复盘**：
  - **做得好的**：`Stage 0/1/2` 全阶段端到端双臂同时成功率刷新至 **`40.0% / 45.0% / 30.0%`**（`Stage 1` 双臂达到历史最高 **`45.0%`**，右臂全阶段保持 `95% / 80% / 55%`，左臂保持 `40% / 50% / 45%`）。
  - **做得坏的 / 待解决**：未改变底层策略自身机制，`Stage 2` 下的 `hover` 悬停超时病灶仍需下一步用 **Critic Warmup + 混合 Stage 采样 + 过程打分 PBRS** 来彻底解决。
  - **当前保留的最优可用资产**：[`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)（搭配 `1A 纯 IK Reach`）。

---

## 2026-12-11 18:45 — 迭代 6：`Critic Warmup + 混合 Stage 采样` 重跑过程打分 PBRS 与合并

- **因为什么（核心病灶）**：
  迭代 4 直接从旧奖励（`~500` 分）切换至 PBRS 奖励（`~15` 分）时未冻结 Actor，旧 Critic 产生 `vf=4911` 的错误价值误差冲击，瞬间冲垮左臂确定性策略均值；同时此前仅在 `Stage 2` 单一阶段采样导致右臂 `Stage 1` 遗忘。
- **提出了什么**：
  引入 **Critic Warmup（前 `15,000` 步重置 Critic 输出头并冻结 Actor）+ `Stage 0/1/2` 按 `20%/30%/50%` 混合采样 + 防拖延小额步数惩罚（`r_time=-0.04`）**，从 `handoff_merged_best.pt` 安全切入过程打分 PBRS 微调，随后将最强左臂与最强右臂合并。
- **改变了什么（算法与实现）**：
  - [`ppo_shared.py`](ppo_shared.py) 新增 `reset_critic()` 与 `update(..., freeze_actor=True)` 分支（冻结期仅裁剪更新 `net.critic` 参数）；
  - [`train.py`](train.py) 新增 `--critic-warmup-steps`、`--mix-stages`；[`dual_arm_env.py`](dual_arm_env.py) 在 `progress_reward` 下加入 `r_time=-0.04`；
  - 将 `pbrs_clean_best_grasp_model.pt` 左臂与 `best_grasp_model.pt` 右臂独立合并为 [`pbrs_merged_best.pt`](checkpoints/pbrs_merged_best.pt)。
- **让什么部分得以提升与“验尸”复盘**：
  - **做得好的**：
    - `Critic Warmup` 彻底消除价值尺度冲击，训练期 `vf` 全程稳定在 `14.5 ~ 47.7`（无左臂崩溃），混合窗口峰值达 `61.0% (L=38% R=84%)`；
    - 左臂在 `Stage 0/1` 创下全历史新高 **`50.0% / 55.0%`**，`Stage 2` 平均最大抬升从 `0.057m` 翻倍增至 **`0.130m`**；
    - 合并版 [`pbrs_merged_best.pt`](checkpoints/pbrs_merged_best.pt) 将 **`Stage 0` 双臂推至 `45.0%`、`Stage 1` 双臂首次突破 `50.0%`**（`55% / 80%`）。
  - **做得坏的与“验尸”原因（`pbrs_clean_best` `Stage 2`：`left=8/20 (ik_fail=3, drop=0, pinch_no_lift=3, hover=6)`, `right=6/20 (ik_fail=0, drop=0, pinch_no_lift=3, hover=11)`）**：
    - 右臂在 PBRS + `r_time=-0.04` 后期因早期保存点偏重 `Stage 0` 且后期探索度下降（`ent` 降至 `0.48`），导致 `Stage 2` 右臂端到端由 `60%` 退回 `30%`（`hover=11`）。
  - **当前保留的最优可用资产**：
    - `Stage 0/1` 最强双臂：[`pbrs_merged_best.pt`](checkpoints/pbrs_merged_best.pt)（`Stage 0: 45.0%`、`Stage 1: 50.0%`、`Stage 2: 20.0%`）；
    - `Stage 2` 最强双臂：[`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)（`Stage 0: 40.0%`、`Stage 1: 45.0%`、`Stage 2: 30.0%`）。


---

## 迭代 7：全局多初值 IK 直达 + 局部 Box-QP 精修 + 腕部 Yaw 对齐与大桌面 Stage 2（`2026-12-11 19:38`）

- **因为什么**：
  1. 原版无约束阻尼伪逆 IK (`J.T @ inv(J@J.T + 1e-2*I)`) 阻尼过大且无关节限位感知，在偏远边缘点易顶死限位（原小 Stage 2 左臂 Reach 失败 `4/20`，平均 `42.2` 步）；
  2. 未做末端 `j7` 偏航角对齐，方块大角度旋转时夹爪易斜撞棱角，造成左右臂成功率不对称；
  3. 主工作台实测尺寸为 `X∈[0.12, 0.60], Y∈[-0.48, +0.48]`，原 Stage 2 仅占不到 1/3 面积。
- **提出了什么**：
  - 吸收 `TRAC-IK`（全局多初值求解最优关节角 $q^*$）与 `mink`（硬限位有界 QP 微分控制）思路，采用**两段式混合 Reach**：远距离沿关节空间全速直达 $q^*$，近处切换纯 NumPy Nesterov 加速箱式约束 QP (`_solve_box_qp`) 闭环精修，并匹配方块最近 90° 边面法向；
  - 基于整张工作台网格可达性实测，将 Stage 2 扩大至 `X∈[0.23, 0.40], |Y|∈[0.14, 0.39], Z∈[0.34, 0.50]`（面积扩大约 **1.9 倍**）。
- **改变了什么**：
  - `dual_arm_env.py`：新增 `_solve_box_qp`、`_get_target_axes`、`_solve_global_ik`，重写 `compute_ik_reach_action`，更新 `CURRICULUM_STAGES[1/2]`；
  - `interactive_demo.py`：将拖拽/滑块边界扩至全桌面可达区间（`X∈[0.20, 0.43], |Y|∈[0.12, 0.42]`），并将默认模型切至全桌面最稳的 `handoff_merged_best.pt`。
- **让什么部分得以提升**：
  - **好的方面**：
    - `Reach` 收敛速度与大桌面可达性：`Stage 0` 左/右 `8.2 / 17.1` 步（`0/20` 失败），`Stage 1` `29.4 / 27.5` 步，**面积扩大 1.9 倍的 Stage 2** 右臂达 **`50.5` 步 (`0/20` 失败，100%)**、左臂 `58.4` 步（`2/20` 失败，90%）；
    - **新大 Stage 2 端到端实测**：`handoff_merged_best.pt` 达到 **左 45.0% / 右 80.0% / 双臂同时 35.0%**（右臂较旧小桌面 `55.0%` 暴涨 `+25.0%`，双臂同时成功打破此前 `30.0%` 纪录）。
  - **坏的方面与根因**：
    - `pbrs_merged_best.pt` 在 `Stage 1` 上端到端从 `50%` 微降到 `25%`（`L=40%, R=75%`），因为旧 Grasp 策略是在固定不转腕的 IK 交接分布上训练的，接入腕部 `yaw` 对齐后关节观测分布略有偏移；
    - 左臂在 Stage 2 仍存在 `45%` vs 右臂 `80%` 的抓持差距，下一步需在新混合 IK 的大桌面交接态上微调/蒸馏拉齐左臂 Grasp。
  - **当前保留最优可用资产**：
    - 全桌面综合与 Stage 2 最强：[`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)（新大 `Stage 2: 35.0%`, `R=80.0%`）。


---

## 迭代 8：IK 顶桌面卡死根因诊断与防碰撞退避/限位排斥补丁（`2026-12-11 20:51`）

- **因为什么（为什么会顶着台面卡死）**：
  1. **关节空间直线插值走出下凹弧线**：阶段 A 执行 `dq = q_star - q` 时，7 个关节同步线性插值在三维笛卡尔空间里映射为弯曲弧线；当 `q_star` 与当前 `q` 跨度过大（实测 `ep=9/12` 达 `1.66 ~ 2.96 rad`）时，弧线中段向下沉降，直接扫进支撑台或主工作台（`z=0.32m`）；
  2. **IK 仅求解几何末端 `site` 忽略连杆体积**：`_solve_global_ik` 仅关注 `gripper_tip` 坐标，不检测前臂、手腕（`joint7` 到指尖长达 `~15cm`）或夹爪外壳是否刮碰台面或 `11cm` 宽支撑台；
  3. **位置伺服执行器遇阻持续硬推**：连杆/手腕一旦被台面顶住停滞，位置伺服 `data.ctrl` 仍持续向台面内累加目标角度，导致物理摩擦力与按压力越顶越死（实测 `ep=9/12` 关节限位余量高达 `0.219 ~ 0.419 rad`，并非顶限位而是顶桌面）；
  4. **高空航点未约束肘部姿态**：原高空航点仅抬高末端 `tip`，大范围边缘点为凑腕部 `yaw` 对齐易压低肘部导致“指尖在上飞、肘腕在下撞桌”。
- **提出了什么**：
  - 在不改动核心架构的前提下，对混合 IK 增加三项防顶死与防贴限位机制：**同构近解防翻肘惩罚** + **远距离进度卡死检测与垂直抬臂脱困** + **Box-QP 关节限位排斥势垒梯度**。
- **改变了什么（算法与实现）**：
  - [`dual_arm_env.py` · `_solve_global_ik`](dual_arm_env.py)：提高 `dist_q` 权重至 `0.35` 并对 `max|q - q_current| > 1.5 rad` 的翻肘异构分支施加 `4.0` 倍超额惩罚，优先同构就地收敛；
  - [`dual_arm_env.py` · `compute_ik_reach_action`](dual_arm_env.py)：新增 `_ik_last_dist / _ik_stall_steps / _ik_escape_steps` 状态，仅在远距离阶段 A（`dist_to_target > 0.06m`）连续 `12` 步进度 `< 2mm` 时触发 `8` 步垂直抬臂（Box-QP 避障脱困并清空缓存重解）；
  - 在阶段 B Box-QP 正则项加入关节限位排斥梯度 $1/d_{\text{hi}} - 1/d_{\text{lo}}$（限幅 `[-1.5, 1.5]`），提前把贴近边界的关节拉回安全区。
- **让什么部分得以提升与“验尸”复盘**：
  - **做得好的**：
    - `test_env.py` 全部通过（`ALL TESTS PASSED`）；
    - Reach 基准测试（20 回合）：`Stage 0` `8.7 / 19.0` 步（`0/20` 失败），`Stage 1` `34.6 / 35.2` 步，`Stage 2` 左 `66.9` 步（`2/20` 失败） / 右 `51.7` 步（`0/20` 失败）；
    - 新大 `Stage 2` 端到端测试（[`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)）：此前顶死失败的 `ep=09` 左臂成功脱困抓起（`left=True, lift=0.062m`），双臂同时成功率保持 **`35.0%`**（`L=40.0%, R=70.0%`）。
  - **做得坏的与下一步**：
    - `Stage 1` 与 `Stage 2` 仍各有 `1~3/20` 极难边缘点在 200 步内未完成 Reach（`Stage 2` 左臂 `40%` 仍明显低于右臂 `70%`）；
    - 下一步应先基于当前稳定版混合 IK 跑一轮 `--ik-handoff` 微调（及右→左对称蒸馏），让左右 Grasp 策略对齐新大桌面交接分布并拉齐左臂。


---

## 迭代 9：新大桌面 `--ik-handoff` + PBRS + Critic Warmup 增量微调（`2.30M -> 2.60M`，`2026-12-11 21:24`）

- **因为什么**：
  1. Stage 2 桌面面积扩大 1.9 倍且引入防顶死混合 IK 与腕部 Yaw 对齐后，原 [`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt) 存在分布偏移，大桌面 Stage 2 左臂仅 `40.0%`、双臂仅 `35.0%`。
- **提出了什么**：
  - 在不覆盖原最优 `checkpoints/` 的前提下，以 `handoff_merged_best.pt` 为起点，启用 `--phase grasp --ik-handoff --progress-reward --critic-warmup-steps 15000 --mix-stages --lr 4e-5`，在新大桌面真实交接态上增量微调 `300,000` 步（保存至 `dual_arm_grasp_rl/checkpoints_v2/`）。
- **改变了什么（算法与实现）**：
  - 全程开启 15k 步 `Critic Warmup` 防止切入 PBRS 时冲击 Actor；
  - `dual_arm_env.py` 阶段 B Box-QP 位置跟踪增益调至 `12.0`（保留 `MAX_DELTA_Q=0.05` 限幅），消除最后 4cm 磨蹭。
- **让什么部分得以提升与“验尸”复盘**：
  - **训练期表现**：`Critic Warmup` 后 `vf` 全程稳在 `19.1 ~ 49.1`，混合窗口成功率末段稳步冲至 **`65.0%`**（左臂窗口峰值 **`70%`**、右臂 **`78%`**，`ent` 收敛至 `0.51`）。
  - **全 Stage 确定性评估（`eval.py --reach-mode ik`, 20 回合）**：
    - `checkpoints_v2/pbrs_clean_best_grasp_model.pt`：`Stage 0: L=35.0% / R=85.0% / Both=30.0%`；`Stage 1: 45.0% / 70.0% / 30.0%`；`Stage 2: 30.0% / 65.0% / 20.0%`；
    - `checkpoints_v2/pbrs_clean_grasp_model.pt`：`Stage 0: L=35.0% / R=85.0% / Both=35.0%`；`Stage 1: 35.0% / 65.0% / 30.0%`；`Stage 2: 30.0% / 70.0% / 30.0%`。
  - **同种子 `Stage 2` 失败归因“验尸”（`seed=42`, `pbrs_clean_grasp_model.pt`, 20 回合）**：
    - `left: ok=11/20 (55.0%), ik_fail=2, drop=2, pinch_no_lift=1, hover=4, avg_max_lift=0.100m`
    - `right: ok=12/20 (60.0%), ik_fail=1, drop=3, pinch_no_lift=1, hover=3, avg_max_lift=0.142m`
  - **做得好的与坏的**：
    - **好**：右臂在 `Stage 0` 刷新全历史最高 **`85.0%`**；同 `seed=42` 大桌面 `Stage 2` 下左臂 `hover` 由 `7` 降至 `4`、成功由 `8/20` 升至 `11/20`（`55.0%`），左右臂已接近均衡（`55% vs 60%`）。
    - **坏**：因 `mix_stages` 下 `50%` 新大 Stage 2 且训练期带 `ent=0.51~0.65` 探索噪声，右臂在新大 `Stage 2` 的 `drop=3` 略升、未超过原 `handoff_merged_best.pt` 在无 `seed` 随机评估上的 `35.0%` 双臂均值；若需继续突破 `60%+`，下一步建议直接用高分右臂（`Stage 0: 85% / Stage 2: 70~80%`）对左臂做 **$C_2$ 对称镜像蒸馏 + 短微调**。
  - **当前保留可用资产**：
    - 原主力全桌面资产完好保留：[`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)；
    - 新版 `Stage 0` 右臂新高资产：[`checkpoints_v2/pbrs_clean_grasp_model.pt`](checkpoints_v2/pbrs_clean_grasp_model.pt)。
