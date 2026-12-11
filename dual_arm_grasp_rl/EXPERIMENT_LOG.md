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
