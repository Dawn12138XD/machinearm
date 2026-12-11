# -*- coding: utf-8 -*-
"""
极简教学版 SAC 强化学习核心算法 (Soft Actor-Critic: ICML 2018)
================================================================
【核心教学架构速览】
  1. ReplayBuffer : 环形经验回放池，存储并无偏抽取 (s, a, r, s', done)
  2. Actor (GaussianPolicy) : 重参数化高斯策略 a = tanh(μ + σ ⊙ ε)，带雅可比修正
  3. Critic (TwinQNetwork)  : 双 Q 价值网络 min(Q1, Q2)，根除高估偏置
  4. SACAgent : 统一调度 Actor/Critic 损失计算、自动熵温 α 调节与 Polyak 软更新
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.normal import Normal


class ReplayBuffer:
    """极简经验回放池 (无依赖、高性能环形缓冲区)"""
    def __init__(self, state_dim: int, action_dim: int, capacity: int = 100000, device: str = "cuda"):
        self.capacity = capacity
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def push(self, s, a, r, s_next, done):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr] = r
        self.next_states[self.ptr] = s_next
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.states[idx], device=self.device),
            torch.as_tensor(self.actions[idx], device=self.device),
            torch.as_tensor(self.rewards[idx], device=self.device),
            torch.as_tensor(self.next_states[idx], device=self.device),
            torch.as_tensor(self.dones[idx], device=self.device),
        )

    def __len__(self):
        return self.size


class Actor(nn.Module):
    """高斯重参数化策略网络: a = tanh(μ + σ ⊙ ε)"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, state: torch.Tensor):
        x = self.net(state)
        mu = self.mu_head(x)
        log_std = torch.clamp(self.log_std_head(x), -20.0, 2.0)
        return mu, log_std

    def sample(self, state: torch.Tensor):
        mu, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mu, std)
        u = dist.rsample()  # 重参数化技巧: u = μ + σ ⊙ ε
        a = torch.tanh(u)   # 动作物理有界映射 [-1, 1]

        # 雅可比行列式对数概率修正: log π(a|s) = log N(u) - Σ log(1 - a^2 + 1e-6)
        log_prob = dist.log_prob(u) - torch.log(1.0 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        eval_action = torch.tanh(mu)  # 评估时使用的确定性均值动作
        return a, log_prob, eval_action


class Critic(nn.Module):
    """双 Q 评判网络: 估算 Q1(s, a) 与 Q2(s, a)"""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        in_dim = state_dim + action_dim
        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, s: torch.Tensor, a: torch.Tensor):
        sa = torch.cat([s, a], dim=-1)
        return self.q1(sa), self.q2(sa)


class SACAgent:
    """SAC 算法总控 (极简核心，直接映射数学公式)"""
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 7,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.2,
        device: str = "cuda",
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.gamma = gamma
        self.tau = tau
        self.target_entropy = -float(action_dim)

        # 1. 策略网络与双 Q 网络
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # 2. 优化器
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr)

        # 3. 自适应温度系数 α 优化器
        self.log_alpha = torch.tensor(np.log(init_alpha), dtype=torch.float32, requires_grad=True, device=self.device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=lr)
        self.alpha = float(self.log_alpha.exp().item())

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> np.ndarray:
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            a, _, eval_a = self.actor.sample(s)
            action = eval_a if evaluate else a
        return action.cpu().numpy()[0]

    def update(self, buffer: ReplayBuffer, batch_size: int = 256):
        if len(buffer) < batch_size:
            return {}

        s, a, r, s_next, done = buffer.sample(batch_size)

        # --- 1. 更新 Critic (软贝尔曼目标) ---
        with torch.no_grad():
            a_next, log_p_next, _ = self.actor.sample(s_next)
            q1_next, q2_next = self.critic_target(s_next, a_next)
            q_target = r + (1.0 - done) * self.gamma * (torch.min(q1_next, q2_next) - self.alpha * log_p_next)

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # --- 2. 更新 Actor (最大化 Q 值与熵) ---
        a_new, log_p_new, _ = self.actor.sample(s)
        q1_new, q2_new = self.critic(s, a_new)
        actor_loss = (self.alpha * log_p_new - torch.min(q1_new, q2_new)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # --- 3. 更新温度 α (对偶梯度下降) ---
        alpha_loss = -(self.log_alpha * (log_p_new + self.target_entropy).detach()).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.alpha = float(self.log_alpha.exp().item())

        # --- 4. Polyak 软更新目标网络 ---
        for tp, p in zip(self.critic_target.parameters(), self.critic.parameters()):
            tp.data.copy_(tp.data * (1.0 - self.tau) + p.data * self.tau)

        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(), "alpha": self.alpha}

    def save(self, path: str, extra_info=None):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "extra_info": extra_info or {},
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic"])
        if "log_alpha" in ckpt:
            self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
            self.alpha = float(self.log_alpha.exp().item())
