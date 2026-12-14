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


---

## 迭代 10：右→左任务空间 $C_2$ 镜像蒸馏与左臂自模仿（SIL）对照实验（`2026-12-11 21:40`）

- **因为什么**：
  - 迭代 9 后右臂已达 `Stage 0: 85% / Stage 2: 70%`，而左臂在新大桌面下仅 `30%~55%`，亟需验证能否通过 $C_2$ 镜像蒸馏或自模仿（SIL）快速拉齐左臂。
- **提出了什么**：
  - 方案 A（任务空间 $C_2$ 镜像蒸馏）：将右臂成功轨迹的末端相对位移通过世界系 $Y=0$ 反射为左臂目标，经左臂真实雅可比 + Box-QP 反解为左臂示范并监督蒸馏；
  - 方案 B（左臂自模仿筛选强化 SIL）：针对“左右手同为单侧固定指+活动指夹爪”导致的镜像失配，改用左臂自身开启探索噪声采集 `left_success=True` 的黄金轨迹，带参数锚定正则（`0.05 * MSE(theta, theta_0)`）温和监督更新左臂并合并最强右臂。
- **改变了什么（算法与实现）**：
  - 新增 [`distill_right_to_left.py`](distill_right_to_left.py)，先后实测方案 A（导出 `checkpoints_v2/sym_distilled_grasp.pt`）与方案 B（导出 `checkpoints_v2/sil_merged_best.pt`）。
- **让什么部分得以提升与“验尸”复盘**：
  - **方案 A 结果**：`200` 局仅采集到 `15` 条左臂镜像成功轨迹（`624` 步），评估 `Stage 2` 左臂跌至 **`0.0%`**。**核心物理根因实锤**：`arm4_final_gripper` 为单侧活动指非对称结构，左右臂安装同一款手爪导致 $Y=0$ 镜像会反转固定指/活动指相对方块的推挤方向；
  - **方案 B 结果**：`200` 局成功采集 `114` 条纯正左臂黄金轨迹（`6,064` 步），`bc_mse` 降至 `0.05442`。全阶段确定性评估：`Stage 0: 30.0%/85.0%/20.0%`、`Stage 1: 35.0%/70.0%/25.0%`、`Stage 2: 30.0%/65.0%/20.0%`；同种子 `seed=42` `Stage 2` 验尸：`left=9/20 (drop=0, pinch_no_lift=3, hover=6, avg_max_lift=0.058m)`、`right=12/20 (drop=0, avg_max_lift=0.175m)`。
  - **客观复盘**：探索噪声轨迹的 MSE 行为克隆会平滑掉左臂原本学到的精确均值动作（`left` 确定性由 `11/20` 退回 `9/20`），反不如纯 RL（`checkpoints_v2/pbrs_clean_grasp_model.pt`）或原主力 [`handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)。
  - **当前保留最优可用资产**：
    - 新大 `Stage 2` 综合最强：[`checkpoints/handoff_merged_best.pt`](checkpoints/handoff_merged_best.pt)（`Stage 2: L=40.0%, R=70.0%, Both=35.0%`）；
    - 同种子 `Stage 2` 左臂最强 & `Stage 0` 右臂最强：[`checkpoints_v2/pbrs_clean_grasp_model.pt`](checkpoints_v2/pbrs_clean_grasp_model.pt)（`Stage 0: R=85.0%, Both=35.0%`；`seed=42` `Stage 2: L=55.0%, R=60.0%`）。


---

## 迭代 11：平滑高度包络与 `10cm` 连续 Box-QP 接管消除 Reach 顿挫（`2026-12-14 16:10`）

- **因为什么**：
  - 左臂方块靠内侧（`y` 较小时）出现“加速 -> 慢下来 -> 突然加速”顿挫现象；根因在于高空航点 (`+0.085m`) 与预抓取位 (`+0.032m`) 在 `xy_dist = 0.065m` 处存在 `5.3cm` 硬阶跃跳变，且阶段 A/B 在 `0.045m` 发生速度增益不连续。
- **提出了什么**：
  - 将高空航点硬切换改为水平距离的**连续平滑高度包络** $z_{\text{hover}} = 0.055 \cdot \text{clip}((xy\_dist - 0.025)/0.075, 0, 1)$，并将 Box-QP 连续接管半径扩大至 `10cm`。
- **改变了什么**：
  - [`dual_arm_env.py` · `compute_ik_reach_action`](dual_arm_env.py)：移除 `xy_dist > 0.065` 硬跳变，改用连续高度包络并在 `dist <= 0.10m` 全程由 Box-QP 平滑收敛。
- **让什么部分得以提升**：
  - **Reach 基准（`Stage 0/1/新大 Stage 2` 各 20 回合）全部达成 `100%` 零失败**：
    - `Stage 0`：`L=6.1 步 (0/20 失败) | R=7.8 步 (0/20 失败)`
    - `Stage 1`：`L=13.8 步 (0/20 失败) | R=14.2 步 (0/20 失败)`
    - `新大 Stage 2`：`L=41.7 步 (0/20 失败) | R=30.6 步 (0/20 失败)`（全部 60 局总耗时仅 `3.06s`）。


---

## 迭代 12：演示台起手抽搐修复与右臂下探推偏（不抬起）复盘（`2026-12-14 16:12`）

- **问题 1（起手不去 Reach 反而往上抬着抽搐）**：
  - **原因**：原卡死检测要求每步距离缩减 `>= 2mm`，在刚起手转手腕对齐 `yaw` 或绕弧线时误判卡死触发 `escape`；且脱困高度写为 `max(tip[2] + 0.08, ...)` 导致目标随 `tip[2]` 不断上窜，加上演示台 `interactive_demo.py` 重置/移动方块时未清空 `_ik_stall_steps / _ik_escape_steps`。
  - **修复**：[`dual_arm_env.py`](dual_arm_env.py) 改为连续 `15` 步末端空间位移 `< 1.2mm` 才判定卡死，脱困高度锁死为 `obj[2] + 0.11`；[`interactive_demo.py`](interactive_demo.py) `_refresh_env_baselines_locked` 同步清空 IK 缓存与卡死计数。复现前 `45` 步 `esc=0` 零误触发。
- **问题 2（刷新方块后右臂偶尔不抬起而是一直向下怼）**：
  - **诊断复现**：对 `DemoController('handoff_merged_best.pt', stage=2)` 轨迹追踪发现，Reach 已正常在 `t=5` 步交接进入 `Grasp`（`pre_dist=0.019m, align=0.994`），但部分大角度/偏远样本在 `Grasp` 下探过程中指尖擦碰方块将其推偏约 `1.5cm`（如 `obj: 0.341 -> 0.356`），导致无法满足口袋闭合门控而一直下压尝试寻找接触。
  - **客观现状**：`eval.py` 复测新大 `Stage 2` 下 `handoff_merged_best.pt` 右臂仍保持 **`80.0%`（8/10）** 成功率，该现象属于当前 `Grasp` RL 策略自身约 `20%` 的失败样本模式，正通过后台运行中的 `checkpoints_v3`（`2.60M -> 3.00M`）进一步微调收敛改善。

---

### Iteration 13 — `checkpoints_v3`（`2.60M -> 3.00M`）PBRS 混合阶段微调与左右择优合并（2026-12-14 16:38）

1. **因为什么（核心病灶）**：
   - `Iteration 11` 扩大 `Stage 2` 工作空间至全桌面后，旧有 `handoff_merged_best.pt` 在新大 `Stage 2` 上右臂虽达 `80%`，但左臂仅 `30%~40%`；而 `v2` (`pbrs_clean_grasp_model.pt`) 左臂提升至 `55%`（`seed=42`）但全 Stage 2 下仅 `30%~35%`，双臂同时成功率最高仅 `30%~35%`。
2. **提出了什么**：
   - 以左右各自历史最强权重合并出 `checkpoints_v2/best_merged_start.pt` 为起点，开启 `--ik-handoff --progress-reward --critic-warmup-steps 15000 --mix-stages --lr 3e-5`，在扩大后的全桌面（混合 Stage 0/1/2）上执行 `2.60M -> 3.00M` 步 PBRS（基于过程打分 $S(s)$）微调（保存至 `checkpoints_v3/`），并在结束后对左右臂独立择优合并。
3. **改变了什么**：
   - 在 `dual_arm_env.py` 与 `train.py` 中全程启用 `--progress-reward` 严格 PBRS 差分塑形（`r_pbrs = 35.0 * (0.99 * S(s') - S(s))`），配合 `15,000` 步 Critic 预热保护策略均值不被价值尺度切换冲击，并在 `3.00M` 步后通过确定性评估与失败“验尸”剥离左右臂表现，将 `checkpoints_v3/pbrs_clean_grasp_model.pt` 的左臂与 `checkpoints/handoff_merged_best.pt` 的右臂合并为 `v3_merged_best.pt`（同步拷贝至 `checkpoints/v3_merged_best.pt` 并设为 `interactive_demo.py` 默认权重）。
4. **让什么部分得以提升（三阶段评估与“验尸”复盘）**：
   - **`v3_final`（`checkpoints_v3/pbrs_clean_grasp_model.pt`）实测**：
     - `eval.py --reach-mode ik`（20 eps）：Stage 0 `L=80.0%, R=80.0%, Both=65.0%`；Stage 1 `L=80.0%, R=65.0%, Both=50.0%`；Stage 2 `L=80.0%, R=50.0%, Both=40.0%`。
     - `seed=42` Stage 2 失败“验尸”（20 eps）：左臂 `15/20 (75%)`（`ik_fail=0, drop=0, pinch_no_lift=2, hover=3, avg_max_lift=0.191m`）——左臂彻底攻克；右臂 `6/20 (30%)`（`ik_fail=0, drop=1, pinch_no_lift=2, hover=11, avg_max_lift=0.080m`）——右臂在后半程以小学习率微调时反而因策略漂移退化到 `hover`。
   - **择优合并 `v3_merged_best.pt` 实测（当前最高可用资产）**：
     - `eval.py --reach-mode ik`（20 eps）：
       - **Stage 0**：左臂 **`80.0%`**，右臂 **`85.0%`**，双臂同时成功 **`70.0%`**；
       - **Stage 1**：左臂 **`80.0%`**，右臂 **`80.0%`**，双臂同时成功 **`65.0%`**；
       - **Stage 2（扩大后全桌面）**：左臂 **`80.0%`**，右臂 **`80.0%`**，双臂同时成功 **`60.0%`**。
   - **全阶段评估对照表（`eval.py --reach-mode ik`, 20 eps/阶段）**：

     | 模型版本 | 训练阶段/步数 | Stage 0 (L / R / Both) | Stage 1 (L / R / Both) | Stage 2 全桌面 (L / R / Both) |
     | --- | --- | --- | --- | --- |
     | `v3_best` (`checkpoints_v3/pbrs_clean_best_grasp_model.pt`) | 过程中最佳保存点（< 3.00M） | `20.0% / 80.0% / 15.0%` | `20.0% / 65.0% / 20.0%` | `30.0% / 60.0% / 30.0%` |
     | `v3_final` (`checkpoints_v3/pbrs_clean_grasp_model.pt`) | 第 3 轮完成（3,000,000 步） | `80.0% / 80.0% / 65.0%` | `80.0% / 65.0% / 50.0%` | `80.0% / 50.0% / 40.0%` |
     | **`v3_merged_best.pt`（当前最优合并）** | **左 `v3_final` + 右 `handoff_merged_best`** | **`80.0% / 85.0% / 70.0%`** | **`80.0% / 80.0% / 65.0%`** | **`80.0% / 80.0% / 60.0%`** |

   - **保留的最优资产**：`dual_arm_grasp_rl/checkpoints_v3/v3_merged_best.pt`（与 `dual_arm_grasp_rl/checkpoints/v3_merged_best.pt`），左臂三阶段稳定 `80%`，右臂 `80%~85%`，双臂全桌面端到端同时成功由 `30%` 翻倍提升至 **`60%`**。
   - **演示视频**：[演示视频：iter13_v3_merged_best_stage2.mp4](videos/iter13_v3_merged_best_stage2.mp4)（Stage 2 连续 4 回合，`seed=42`，`3/4` 回合双臂同时成功抓起）。

---

### Iteration 14 — 防策略漂移机制升级（KL Anchor + 单臂冻结 + 防熵坍塌）与右臂精修启动（2026-12-14 16:50）

1. **因为什么（核心病灶）**：
   - `Iteration 13` 中 `v3_final` 右臂在后半程续训中发生策略漂移，Stage 2 从 `80%` 退化到 `50%`（`seed=42` 验尸 `6/20`，`hover=11`）。根因有三：① 训练末尾策略熵 `ent` 从 `0.54` 坍塌至 `0.01~0.03`，动作方差过小导致边缘样本负梯度直接把确定性均值推入“悬停保底”；② 缺乏相对于初始强策略的 KL 锚定约束；③ 双臂对称更新，无法在左臂已达 `80%` 时锁死左臂仅精修右臂。
2. **提出了什么（结合前沿防漂移方案）**：
   - 借鉴 2024–2025 机器人策略微调前沿（DPPO/FDPP 的参考策略 KL 约束与双臂非对称冻结策略），为 `SharedPPOAgent` 引入 **KL Anchor 锚定损失 + 单臂冻结更新（`--train-sides`）+ 熵正则/最小对数标准差下限保护（`--ent-coef` / `--min-logstd`）**。
3. **改变了什么（代码实现）**：
   - [`ppo_shared.py`](ppo_shared.py) `SharedPPOAgent`：新增 `snapshot_anchor()` 保存冻结参考策略 $\pi_{\text{anchor}}$；`update()` 仅更新 `train_sides` 指定的机械臂，在非 warmup 阶段增加解析高斯 KL 惩罚 $\beta_{\text{kl}} \cdot D_{\mathrm{KL}}(\pi_{\text{anchor}}(\cdot|s) \parallel \pi_\theta(\cdot|s))$，并在每次 `opt.step()` 后将 `actor_logstd` 截断在 `>= min_logstd`。
   - [`train.py`](train.py) `parse_args` / `main`：新增 `--train-sides`、`--kl-anchor-coef`、`--ent-coef`、`--min-logstd` 参数；在 `--resume` 加载后调用 `snapshot_anchor()`，且单臂训练时按选中臂成功率保存 `best_grasp_model.pt`。
4. **让什么部分得以提升（三阶段评估、验尸对比与标准对照表）**：
   - **做得好的部分**：右臂成功摆脱了后半程漂移退化（`ent` 稳定维持在 `0.42 -> 1.13`，`kl_anchor` 稳定在 `~0.70`），`eval.py` 三阶段确定性评估中右臂全部冲上 **`90.0%`**，Stage 2 全桌面双臂同时成功率由 `60.0%` 刷新至 **`70.0%`**（Stage 0 达 **`75.0%`**）；`seed=42` Stage 2 验尸显示右臂 `hover` 从 `v3_final` 的 `11` 次暴降至 `4` 次（`13/20, 65%`），`avg_max_lift=0.133m`；同时左臂因单臂冻结严格零退化。
   - **做得坏的部分 / 残余瓶颈**：左臂固定在 `80.0%`（尚有 `3` 次 `hover` 与 `2` 次 `pinch_no_lift`），右臂 `seed=42` 仍有 `2` 次 `drop` 与 `4` 次 `hover`（多为大角度边缘样本指尖推偏）。
   - **全阶段评估对照表（`eval.py --reach-mode ik`, 20 eps/阶段）**：

     | 模型版本 | 训练阶段/步数 | Stage 0 (L / R / Both) | Stage 1 (L / R / Both) | Stage 2 全桌面 (L / R / Both) |
     | --- | --- | --- | --- | --- |
     | `v3_merged_best.pt`（上轮基线） | 第 3 轮左臂 + 原最优右臂 | `80.0% / 85.0% / 70.0%` | `80.0% / 80.0% / 65.0%` | `80.0% / 80.0% / 60.0%` |
     | `v4_best` (`checkpoints_v4/pbrs_clean_best_grasp_model.pt`) | 第 4 轮过程中最佳（右单修） | `80.0% / 90.0% / 75.0%` | `80.0% / 80.0% / 65.0%` | `80.0% / 80.0% / 60.0%` |
     | **`v4_final` / `v4_best_all.pt`（当前最高）** | **第 4 轮完成（3,300,000 步）** | **`80.0% / 90.0% / 75.0%`** | **`80.0% / 90.0% / 70.0%`** | **`80.0% / 90.0% / 70.0%`** |

   - **保留的最优资产**：`dual_arm_grasp_rl/checkpoints_v4/pbrs_clean_grasp_model.pt`（已同步至 `dual_arm_grasp_rl/checkpoints/v4_best_all.pt` 并设为 `interactive_demo.py` 默认权重）。
   - **演示视频**：[演示视频：iter14_v4_kl_anchor_stage2.mp4](videos/iter14_v4_kl_anchor_stage2.mp4)（Stage 2 连续 4 回合，`seed=42`，右臂 `3/4` 成功且最高抬升 `0.492m`）。

---

### Bug 修复 — 支撑台穿模与方块压陷修复（2026-12-14 17:38）

- **复现现象**：交互演示台抓取过程中，小方块与黑色指垫半截陷进灰色支撑台顶面，白色指爪外壳也存在穿台现象。
- **物理/代码根因**：
  1. `scene_builder.py` 中 `worktable_top` 与 `{side}_pedestal_geom` 未设置高刚度接触参数，沿用 MuJoCo 默认偏软的 `solref=[0.02, 1.0]`，强关节伺服下压时把 `0.06 kg` 方块与指垫压陷进支撑台；
  2. `arm4` 原生 `joint7`/`joint8` 白色外壳网格均为纯视觉几何体（`contype=0, conaffinity=0`）。
- **修复实现及代码出处**：
  - 在 [`scene_builder.py`](scene_builder.py)（`worktable_top` 与 `{side}_pedestal_geom`）显式设置硬接触参数 `solref=[0.004, 1.0]`、`solimp=[0.98, 0.995, 0.0005, 0.5, 2.0]`，大幅提升支撑面接触刚度，阻止方块与指垫被压陷穿入台面；
  - 在 [`scene_builder.py`](scene_builder.py) `joint7` 上新增手爪底座简化防碰盒 `gripper_base_col`（`pos=[0.055, -0.030, 0.025], size=[0.034, 0.042, 0.045]`, `contype=4, conaffinity=2`），挡住手爪双圆筒电机外壳横穿高支撑台，同时不遮挡前端指垫。
- **复测验证与全阶段评估对照表（`eval.py --reach-mode ik`, 20 eps/阶段）**：

  | 模型版本 | 物理环境配置 | Stage 0 (L / R / Both) | Stage 1 (L / R / Both) | Stage 2 全桌面 (L / R / Both) |
  | --- | --- | --- | --- | --- |
  | `v4_best_all.pt` | 修复前（默认软接触 `solref=0.02`） | `80.0% / 90.0% / 75.0%` | `80.0% / 90.0% / 70.0%` | `80.0% / 90.0% / 70.0%` |
  | **`v4_best_all.pt`** | **修复后（硬接触 + 手爪底座防碰盒 `gripper_base_col`）** | **`85.0% / 95.0% / 80.0%`** | **`70.0% / 90.0% / 60.0%`** | **`90.0% / 90.0% / 80.0%`** |

- **演示视频**：[演示视频：iter14_base_col_stage2.mp4](videos/iter14_base_col_stage2.mp4)（Stage 2 连续 4 回合，`seed=42`）。

---

### Bug 修复 — 顶台卡死解套与掉落 IK 垂直避障重抓状态机（2026-12-14 17:55）

- **复现现象**：抓偏后爪子持续顶死在支撑台顶面直到 200 步耗尽；方块夹偏掉落桌面后若直接切回 `reach`，爪子会斜着擦撞高支撑台侧壁，且参考高度 `_surface_z` 仍停留在原支撑台高度。
- **物理/代码根因**：`interactive_demo.py` 原先只有 `reach <-> grasp` 二态切换（仅在 `dist > 0.080` 且无指垫接触时才退出 `grasp`），既无法识别“贴台无位移顶死”，也缺少“张爪垂直抬升越过支撑台”的避障过渡态。
- **修复实现及代码出处**：
  - 在 [`dual_arm_env.py`](dual_arm_env.py) 新增 `compute_ik_retract_action(side, safe_z)`，复用 Box-QP 生成张爪垂直抬升避障动作；
  - 在 [`interactive_demo.py`](interactive_demo.py) `_step_once_locked` 升级为 `reach / grasp / retract / safe_hold` 状态机：检测到贴台连续 15 步位移 `< 2mm`（`jammed`）或方块掉落（`dropped_off`）或 `lost_far` 时，先切入 `retract` 张爪垂直抬升至高于支撑台 `11cm`，到位后动态更新掉落在桌面内方块的 `_surface_z` 再切回 `reach` 重抓（每回合每臂最多恢复 3 次，掉出桌外则切 `safe_hold` 悬停）。
- **复测验证结果**：
  - `test_env.py` 输出 `ALL TESTS PASSED`；
  - 在用户视频同款失败位姿（`left=[0.326, 0.194, 0.436, 2.16]`、`right=[0.276, -0.305, 0.350, 0.45]`）下实测：左臂于 `step=031` 触发 `grasp -> retract` 抬升避障，`step=043` 切回 `reach`，`step=051` 二次切入 `grasp` 并最终成功抓取抬升 **`0.201m`**（`left_pinched=True, left_success=True`）；右臂也正常多次触发 `retract` 脱离台面未再顶死。
- **演示视频**：[演示视频：iter14_retract_recovery.mp4](videos/iter14_retract_recovery.mp4)（同款失败位姿实测全过程）。
