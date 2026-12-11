# -*- coding: utf-8 -*-
"""
MuJoCo 7-DOF 机械臂 PPO 强化学习核心算法引擎 (智能逆运动学与控制)
================================================================================
【一、系统架构与数据流逻辑 (Architecture & Pipeline)】

       [MuJoCo 7-DOF 机械臂环境 (ArmEnv)]
                       │
             (obs, reward, done)
                       ▼
       [经验轨迹缓冲区 (RolloutBuffer)] ───► 计算 GAE-λ 优势与累积收益 Return
                       │
               (Mini-batch 采样)
                       ▼
       [双支路网络 (ActorCritic)] ─────────► 计算新动作概率比率 ratio 与状态价值 V(s)
                       │
                       ▼
       [核心算法总控 (PPOAgent)] ──────────► PPO-Clip 目标损失 + 价值均方误差 + 策略熵正则
                       │
                       ▼
  [自适应学习率退火器 (AdaptiveLRScheduler)] ──► 动态监测末端距离：遇平台期/反复横跳自动退火 lr
                       │
                       ▼
         [模型快照归档 (Checkpoints)] ─────► 自动持久化 latest_model.pt 与 best_model.pt

================================================================================
【二、核心超参数全局速查表 (Hyperparameter Master Index)】
* 请在此处一站式查找、阅读与定位所有关键参数！*

┌──────────────────┬───────────┬──────────────┬────────────────────────┬──────────────────────────────────────────┐
│ 参数变量名        │ 默认基准值 │ 推荐微调区间  │ 所在代码/类位置         │ 物理意义与调优影响                       │
├──────────────────┼───────────┼──────────────┼────────────────────────┼──────────────────────────────────────────┤
│ lr (学习率)      │ 3e-4      │ 1e-5 ~ 5e-4  │ PPOAgent.__init__      │ 梯度下降步长。前期宏观粗搜用 3e-4，      │
│                  │           │              │ (train.py --lr)        │ 后期微观微调需退火至 5e-5 ~ 1e-4 防止横跳│
│ total_steps      │ 200,000   │ 10万 ~ 100万 │ train.py --total_steps │ 本次训练的总交互环境步数                 │
│ buffer_size      │ 2048      │ 1024 ~ 4096  │ RolloutBuffer.__init__ │ PPO 单轮采样经验池大小 (决定样本多样性)  │
│ update_epochs    │ 10        │ 4 ~ 15       │ PPOAgent.update        │ 单轮缓冲区数据重复训练更新的轮数 (Epoch) │
│ batch_size       │ 64        │ 32 ~ 128     │ PPOAgent.update        │ 神经网络单次反向传播 Mini-batch 样本数   │
│ clip_coef (ε)    │ 0.20      │ 0.10 ~ 0.30  │ PPOAgent.__init__      │ PPO-Clip 概率裁剪比率 (限制单次更新剧烈度│
│ vf_coef (c1)     │ 0.50      │ 0.25 ~ 0.50  │ PPOAgent.__init__      │ Critic 价值均方误差在总损失中的权重系数  │
│ ent_coef (c2)    │ 0.01      │ 0.001 ~ 0.02 │ PPOAgent.__init__      │ 策略熵正则权重 (鼓励高斯方差探索，防早熟)│
│ gamma (γ)        │ 0.99      │ 0.95 ~ 0.995 │ RolloutBuffer.compute  │ 远期回报折扣因子 (0.99 对应约 100 步视界)│
│ gae_lambda (λ)   │ 0.95      │ 0.90 ~ 0.98  │ RolloutBuffer.compute  │ 广义优势估计方差-偏差权衡因子            │
│ max_grad_norm    │ 0.50      │ 0.30 ~ 1.00  │ PPOAgent.update        │ 全局梯度范数截断上限 (防止梯度爆炸)      │
│ decay_factor     │ 0.75      │ 0.60 ~ 0.85  │ AdaptiveLRScheduler    │ 触发平台期或横跳震荡时学习率乘性衰减比例 │
│ min_lr           │ 1e-5      │ 1e-6 ~ 2e-5  │ AdaptiveLRScheduler    │ 学习率退火保护底线，防止步长归零冻结     │
└──────────────────┴───────────┴──────────────┴────────────────────────┴──────────────────────────────────────────┘

================================================================================
【三、核心类职责速览 (Class Catalog)】
  1. `ActorCritic`         : 连续动作高斯策略与状态价值双支路深度神经网络
  2. `RolloutBuffer`       : 在线交互轨迹暂存器，提供 GAE-λ 优势与累积收益计算
  3. `AdaptiveLRScheduler` : 智能自适应退火器，检测末端定位误差停滞与横跳并动态调降 lr
  4. `PPOAgent`            : PPO 算法更新执行器、损失函数计算与模型快照存储总控
================================================================================
"""

import os
import math
from collections import deque
from typing import Tuple, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """正交初始化辅助函数 (Orthogonal Initialization)"""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def actor_network(state_dim, action_dim):
    return nn.Sequential(
        layer_init(nn.Linear(state_dim, 256)),
        nn.LayerNorm(256),
        nn.Tanh(),
        layer_init(nn.Linear(256, 256)),
        nn.LayerNorm(256),
        nn.Tanh(),
        layer_init(nn.Linear(256, 128)),
        nn.Tanh(),
        layer_init(nn.Linear(128, action_dim), std=0.01),  # 输出层小增益 0.01 保证初态动作平缓柔顺
    )


class ActorCritic(nn.Module):
    """
    高精度连续动作 Actor-Critic 复合神经网络
    ----------------------------------------------------------------------------
    【类属性与参数创建/引用清单】
      * self.state_dim    : [创建] int, 观测状态向量输入维度 (3-DOF 模式为 28 维, 6-DOF 模式为 35 维)
      * self.action_dim   : [创建] int, 控制输出动作维度 (7-DOF 机械臂 7 个关节增量, 默认 7)
      * self.actor        : [创建] nn.Sequential, 4 层策略全连接前馈网络 (state_dim -> 256 -> 256 -> 128 -> action_dim)
      * self.actor_logstd : [创建] nn.Parameter, 可学习高斯对角探索方差对数 (初值 -0.5 对应 std ≈ 0.60)
      * self.critic       : [创建] nn.Sequential, 4 层价值全连接前馈网络 (state_dim -> 256 -> 256 -> 128 -> 1)
    ----------------------------------------------------------------------------
    """
    def __init__(self, state_dim: int, action_dim: int = 7):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim

        # 1. 策略网络 (Actor MLP: 提取状态特征并映射为 7 关节目标动作均值)
        self.actor = actor_network(state_dim, action_dim)

        # 连续动作对角高斯标准差对数 (可学习探索参数, 初始值 -0.5 对应 std = exp(-0.5) ≈ 0.606)
        self.actor_logstd = nn.Parameter(torch.ones(1, action_dim) * -0.5)

        # 2. 价值网络 (Critic MLP: 评估当前环境状态的累积折现回报期望标量 V(s))
        self.critic = nn.Sequential(
            layer_init(nn.Linear(state_dim, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            layer_init(nn.Linear(256, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """评估输入状态的状态价值标量 V(s)"""
        return self.critic(x)

    def get_action_and_value(
        self, x: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向推断：返回采样动作、动作对数概率、策略分布熵与状态价值
        """
        action_mean = torch.tanh(self.actor(x))  # 均值输出严格截断于 [-1, 1]
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)

        if action is None:
            action = probs.sample()
            # 环境执行时限幅，缓冲区保留原始高斯样本。

        log_prob = probs.log_prob(action).sum(axis=-1)
        entropy = probs.entropy().sum(axis=-1)
        value = self.critic(x)

        return action, log_prob, entropy, value

    def act_deterministic(self, x: torch.Tensor) -> torch.Tensor:
        """确定性推断模式 (用于评测、ONNX 导出与工程部署，剔除高斯随机探索扰动)"""
        with torch.no_grad():
            return torch.tanh(self.actor(x))


class RolloutBuffer:
    """
    PPO 经验轨迹回放采样缓存区 (含 GAE-λ 广义优势估计)
    ----------------------------------------------------------------------------
    【类属性与参数创建/引用清单】
      * self.buffer_size : [创建] int, 单轮交互采样最大步数上限 (默认 2048)
      * self.state_dim   : [创建] int, 观测状态维度
      * self.action_dim  : [创建] int, 动作输出维度
      * self.device      : [创建] torch.device, 计算设备 (CUDA GPU 或 CPU)
      * self.states      : [创建] np.ndarray (buffer_size, state_dim), 观测状态序列
      * self.actions     : [创建] np.ndarray (buffer_size, action_dim), 执行动作序列
      * self.rewards     : [创建] np.ndarray (buffer_size,), 单步奖励序列
      * self.timeout_values : [创建] np.ndarray，外部截断时重置前状态的价值
      * self.dones       : [创建] np.ndarray (buffer_size,), 回合终止/截断标志序列
      * self.values      : [创建] np.ndarray (buffer_size,), Critic 预测状态价值序列
      * self.log_probs   : [创建] np.ndarray (buffer_size,), 动作对数概率序列
      * self.advantages  : [创建] np.ndarray (buffer_size,), GAE 优势函数序列
      * self.returns     : [创建] np.ndarray (buffer_size,), 目标折现累积收益序列
      * self.pos         : [创建] int, 当前写入经验指针索引
    ----------------------------------------------------------------------------
    """
    def __init__(self, buffer_size: int, state_dim: int, action_dim: int, device: torch.device):
        self.buffer_size = buffer_size
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        self.reset()

    def reset(self):
        """重置并清空经验池"""
        self.states = np.zeros((self.buffer_size, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.buffer_size, self.action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.buffer_size,), dtype=np.float32)
        self.dones = np.zeros((self.buffer_size,), dtype=np.float32)
        self.timeout_values = np.zeros(self.buffer_size, dtype=np.float32)
        self.values = np.zeros((self.buffer_size,), dtype=np.float32)
        self.log_probs = np.zeros((self.buffer_size,), dtype=np.float32)
        self.advantages = np.zeros((self.buffer_size,), dtype=np.float32)
        self.returns = np.zeros((self.buffer_size,), dtype=np.float32)
        self.pos = 0

    def add(self, state: np.ndarray, action: np.ndarray, reward: float, done: bool, value: float, log_prob: float,
            *, timeout_value: float = 0.0):
        """向缓冲区追加一拍转移样本 (s, a, r, d, V, log_p)"""
        if self.pos >= self.buffer_size:
            raise IndexError("RolloutBuffer 溢出，超过预设最大步数 buffer_size")
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = float(done)
        self.timeout_values[self.pos] = timeout_value
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        self.pos += 1

    def compute_returns_and_advantages(
        self,
        next_value: float,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        """
        反向时序递推广义优势估计 GAE-λ：
          δ_t = r_t + γ * [(1-d_t)V(s_{t+1}) + timeout_value_t] - V(s_t)
          A_t = δ_t + γ * λ * (1 - d_t) * A_{t+1}
          R_t = A_t + V(s_t)
        """
        last_gae_lam = 0.0
        for t in reversed(range(self.pos)):
            continuation = 1.0 - self.dones[t]
            next_val = next_value if t == self.pos - 1 else self.values[t + 1]
            bootstrap = continuation * next_val + self.timeout_values[t]
            delta = self.rewards[t] + gamma * bootstrap - self.values[t]
            last_gae_lam = delta + gamma * gae_lambda * continuation * last_gae_lam
            self.advantages[t] = last_gae_lam

        self.returns = self.advantages + self.values


class AdaptiveLRScheduler:
    """
    智能自适应学习率退火器 (平台期检测 + 震荡横跳阻尼退火)
    ----------------------------------------------------------------------------
    【类属性与参数创建/引用清单】
      * self.optimizer            : [创建] optim.Optimizer, 关联的 PyTorch 优化器句柄
      * self.initial_lr           : [创建] float, 初始基准学习率 (默认 3e-4)
      * self.current_lr           : [创建] float, 当前生效的学习率数值
      * self.min_lr               : [创建] float, 学习率退火保护底线 (默认 1e-5), 防止学习步长归零
      * self.decay_factor         : [创建] float, 每次触发退火时的乘性缩放因子 (默认 0.75)
      * self.patience             : [创建] int, 允许平台期维持的最大更新轮数 (默认 4 轮无改善即退火)
      * self.plateau_threshold_mm : [创建] float, 判定为停滞的极差阈值 (默认 2.5 mm)
      * self.oscillation_std_mm   : [创建] float, 判定为反复横跳的标准差阈值 (默认 4.5 mm)
      * self.cooldown             : [创建] int, 退火生效后的冷却更新轮数 (默认 2 轮内不重复退火)
      * self.history              : [创建] deque(maxlen=15), 记录最近各更新轮次的滑动平均定位误差 (mm)
      * self.cooldown_counter     : [创建] int, 冷却倒计时计数器
      * self.stagnant_counter     : [创建] int, 连续未改善轮数计数器
      * self.best_metric          : [创建] float, 历史所见最低平均定位误差 (mm)
    ----------------------------------------------------------------------------
    """
    def __init__(
        self,
        optimizer: optim.Optimizer,
        initial_lr: float = 3e-4,
        min_lr: float = 1e-5,
        decay_factor: float = 0.75,
        patience: int = 4,
        plateau_threshold_mm: float = 2.5,
        oscillation_std_mm: float = 4.5,
        cooldown: int = 2,
    ):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.current_lr = initial_lr
        self.min_lr = min_lr
        self.decay_factor = decay_factor
        self.patience = patience
        self.plateau_threshold_mm = plateau_threshold_mm
        self.oscillation_std_mm = oscillation_std_mm
        self.cooldown = cooldown

        self.history = deque(maxlen=15)
        self.cooldown_counter = 0
        self.stagnant_counter = 0
        self.best_metric = float("inf")

    def step(self, current_metric_mm: float) -> Tuple[float, Optional[str]]:
        """
        监测当前定位误差指标并执行自适应退火：
        :param current_metric_mm: 当前更新周期的平均定位误差 (mm)
        :return: (当前学习率, 触发退火的原因说明[若未触发则为None])
        """
        self.history.append(current_metric_mm)

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            return self.current_lr, None

        # 跟踪历史最优
        if current_metric_mm < self.best_metric - 1.0:
            self.best_metric = current_metric_mm
            self.stagnant_counter = 0
        else:
            self.stagnant_counter += 1

        trigger_reason = None

        if len(self.history) >= 5:
            recent_vals = list(self.history)[-5:]
            spread = max(recent_vals) - min(recent_vals)
            val_std = float(np.std(recent_vals))

            # 1. 检测【反复横跳 / 震荡过冲 (Oscillation)】：
            # 若末端误差在极值两侧剧烈震荡 (标准差过大且连续符号变化)，说明步长过大在最优谷底横跳
            diffs = np.diff(recent_vals)
            sign_flips = np.sum(diffs[:-1] * diffs[1:] < 0)
            if sign_flips >= 2 and val_std > self.oscillation_std_mm:
                trigger_reason = f"检测到末端误差频繁反复横跳 (标准差 {val_std:.1f}mm, 震荡变号 {sign_flips} 次)"

            # 2. 检测【平台期停滞 (Plateau)】：
            # 连续 patience 次无显著下探且极差极小 (说明陷入局部浅平舒适区)
            elif self.stagnant_counter >= self.patience and spread < self.plateau_threshold_mm:
                trigger_reason = f"检测到末端误差处于平台期停滞 (近5轮极差仅 {spread:.1f}mm, 连续 {self.stagnant_counter} 轮无突破)"

        if trigger_reason and self.current_lr > self.min_lr + 1e-7:
            old_lr = self.current_lr
            self.current_lr = max(self.min_lr, self.current_lr * self.decay_factor)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.current_lr
            self.cooldown_counter = self.cooldown
            self.stagnant_counter = 0
            full_msg = f"{trigger_reason} -> 学习率退火: {old_lr:.2e} => {self.current_lr:.2e}"
            return self.current_lr, full_msg

        return self.current_lr, None


class PPOAgent:
    """
    PPO 强化学习智能体优化总控器
    ----------------------------------------------------------------------------
    【类属性与参数创建/引用清单】
      * self.device       : [创建] torch.device, 训练计算设备 (CUDA GPU 或 CPU)
      * self.lr           : [创建] float, 初始基准学习率 (默认 3e-4, 调参请直接传参或 train.py --lr)
      * self.gamma        : [创建] float, 回报折扣因子 (默认 0.99)
      * self.gae_lambda   : [创建] float, GAE 衰减因子 (默认 0.95)
      * self.clip_coef    : [创建] float, PPO-Clip 概率裁剪比率 (默认 0.20)
      * self.vf_coef      : [创建] float, 价值损失权重系数 (默认 0.50)
      * self.ent_coef     : [创建] float, 策略熵探索正则系数 (默认 0.01)
      * self.max_grad_norm: [创建] float, 全局梯度范数截断上限 (默认 0.50)
      * self.network      : [创建] ActorCritic 实例, 双支路神经网络
      * self.optimizer    : [创建] optim.Adam 优化器
      * self.scheduler    : [创建] AdaptiveLRScheduler 实例, 智能学习率自适应退火器
    ----------------------------------------------------------------------------
    """
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 7,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.20,
        vf_coef: float = 0.50,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.50,
        enable_adaptive_lr: bool = True,
        min_lr: float = 1e-5,
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm

        # 1. 神经网络与 Adam 优化器初始化
        self.network = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)

        # 2. 自适应平台期与横跳退火器初始化
        self.enable_adaptive_lr = enable_adaptive_lr
        self.scheduler = AdaptiveLRScheduler(
            optimizer=self.optimizer,
            initial_lr=lr,
            min_lr=min_lr,
            decay_factor=0.75,
            patience=4,
            plateau_threshold_mm=2.5,
            oscillation_std_mm=4.5,
        )

    def select_action(self, state: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """在线环境交互时的动作采样"""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, _, value = self.network.get_action_and_value(state_t)
        return (
            action.squeeze(0).cpu().numpy(),
            float(log_prob.item()),
            float(value.item()),
        )

    def update(
        self,
        buffer: RolloutBuffer,
        batch_size: int = 64,
        update_epochs: int = 10,
    ) -> Dict[str, float]:
        """
        批量多轮 Mini-batch 梯度下降更新 PPO 损失：
          L_total = L_clip + c1 * L_value - c2 * L_entropy
        """
        b_states = torch.as_tensor(buffer.states[:buffer.pos], dtype=torch.float32, device=self.device)
        b_actions = torch.as_tensor(buffer.actions[:buffer.pos], dtype=torch.float32, device=self.device)
        b_log_probs = torch.as_tensor(buffer.log_probs[:buffer.pos], dtype=torch.float32, device=self.device)
        b_advantages = torch.as_tensor(buffer.advantages[:buffer.pos], dtype=torch.float32, device=self.device)
        b_returns = torch.as_tensor(buffer.returns[:buffer.pos], dtype=torch.float32, device=self.device)

        # 优势标量规范化 (白化，抑制梯度方差)
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        total_samples = buffer.pos
        indices = np.arange(total_samples)

        pg_losses, v_losses, ent_losses = [], [], []

        for _ in range(update_epochs):
            np.random.shuffle(indices)
            for start_idx in range(0, total_samples, batch_size):
                end_idx = start_idx + batch_size
                mb_indices = indices[start_idx:end_idx]

                _, new_log_prob, entropy, new_value = self.network.get_action_and_value(
                    b_states[mb_indices], b_actions[mb_indices]
                )

                # 1. PPO-Clip 目标损失 (重要性采样比率裁剪)
                log_ratio = new_log_prob - b_log_probs[mb_indices]
                ratio = torch.exp(log_ratio)
                mb_adv = b_advantages[mb_indices]
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * mb_adv
                pg_loss = - torch.min(surr1, surr2).mean()

                # 2. 价值网络均方误差损失
                v_loss = 0.5 * ((new_value.view(-1) - b_returns[mb_indices]) ** 2).mean()

                # 3. 策略熵正则损失 (鼓励高斯对角方差探索)
                ent_loss = entropy.mean()

                # 总联合损失函数反向传播
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * ent_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(ent_loss.item())

        return {
            "loss/policy": float(np.mean(pg_losses)),
            "loss/value": float(np.mean(v_losses)),
            "loss/entropy": float(np.mean(ent_losses)),
        }

    def step_adaptive_lr(self, current_avg_dist_mm: float) -> Tuple[float, Optional[str]]:
        """调度自适应学习率退火器"""
        if not self.enable_adaptive_lr:
            return self.get_lr(), None
        new_lr, reason = self.scheduler.step(current_avg_dist_mm)
        self.lr = new_lr
        return new_lr, reason

    def get_lr(self) -> float:
        """查询当前优化器生效的学习率"""
        for param_group in self.optimizer.param_groups:
            return float(param_group["lr"])
        return self.lr

    def set_lr(self, new_lr: float):
        """手动修改当前学习率数值"""
        self.lr = float(new_lr)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.lr
        self.scheduler.current_lr = self.lr

    def save(self, file_path: str, extra_info: Optional[Dict[str, Any]] = None):
        """
        保存权重检查点与训练状态元数据 (含优化器一阶动量与二阶方差)
        """
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        checkpoint = {
            "model_state": self.network.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "lr": self.get_lr(),
        }
        if extra_info is not None:
            checkpoint["extra_info"] = extra_info
        torch.save(checkpoint, file_path)

    def load(self, file_path: str) -> Dict[str, Any]:
        """
        加载权重检查点与优化器状态，恢复连续优化
        """
        checkpoint = torch.load(file_path, map_location=self.device, weights_only=True)
        self.network.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        if "lr" in checkpoint:
            self.set_lr(checkpoint["lr"])
        return checkpoint.get("extra_info", {})
