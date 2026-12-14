"""对称共享 8 维 PPO 算法与双臂独立 GAE 经验缓冲区。

设计要点：
    - 左右臂共享同一个 ActorCritic(37 -> 8) 策略与价值网络；
    - DualRolloutBuffer 为左臂和右臂分别维护时间序列，独立计算 GAE-λ 优势与回报，
      再合并为统一 mini-batch 进行 PPO-Clip 更新。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal


def _layer_init(layer: nn.Linear, std: float = float(np.sqrt(2)), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """连续动作高斯策略与状态价值双支路网络。"""

    def __init__(self, obs_dim: int = 37, action_dim: int = 8) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            _layer_init(nn.Linear(256, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            _layer_init(nn.Linear(256, 128)),
            nn.LayerNorm(128),
            nn.Tanh(),
            _layer_init(nn.Linear(128, action_dim), std=0.01),
            nn.Tanh(),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, action_dim), -1.0))

        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            _layer_init(nn.Linear(256, 256)),
            nn.LayerNorm(256),
            nn.Tanh(),
            _layer_init(nn.Linear(256, 128)),
            nn.LayerNorm(128),
            nn.Tanh(),
            _layer_init(nn.Linear(128, 1), std=1.0),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(x)
        logstd = torch.clamp(self.actor_logstd.expand_as(mean), -3.0, -0.3)
        std = torch.exp(logstd)
        dist = Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.critic(x).squeeze(-1)
        return action, logprob, entropy, value


class DualRolloutBuffer:
    """为左右两臂分别记录轨迹并独立计算 GAE-λ 的缓冲区。"""

    def __init__(self, num_steps: int, obs_dim: int, action_dim: int, device: torch.device) -> None:
        self.num_steps = num_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        # 维度 0 为时间步，维度 1 为臂索引 (0=left, 1=right)
        self.obs = torch.zeros((num_steps, 2, obs_dim), dtype=torch.float32, device=device)
        self.actions = torch.zeros((num_steps, 2, action_dim), dtype=torch.float32, device=device)
        self.logprobs = torch.zeros((num_steps, 2), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((num_steps, 2), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, 2), dtype=torch.float32, device=device)
        self.values = torch.zeros((num_steps, 2), dtype=torch.float32, device=device)
        self.ptr = 0

    def add(
        self,
        obs_lr: torch.Tensor,
        act_lr: torch.Tensor,
        logprob_lr: torch.Tensor,
        reward_lr: torch.Tensor,
        done_lr: torch.Tensor,
        value_lr: torch.Tensor,
    ) -> None:
        self.obs[self.ptr] = obs_lr
        self.actions[self.ptr] = act_lr
        self.logprobs[self.ptr] = logprob_lr
        self.rewards[self.ptr] = reward_lr
        self.dones[self.ptr] = done_lr
        self.values[self.ptr] = value_lr
        self.ptr += 1

    def reset(self) -> None:
        self.ptr = 0

    def compute_gae(
        self,
        next_obs_lr: torch.Tensor,
        next_done_lr: torch.Tensor,
        network: ActorCritic | Dict[str, ActorCritic],
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            if isinstance(network, dict):
                v_l = network["left"].get_value(next_obs_lr[0:1]).squeeze(-1)
                v_r = network["right"].get_value(next_obs_lr[1:2]).squeeze(-1)
                next_value = torch.cat([v_l, v_r], dim=0)
            else:
                next_value = network.get_value(next_obs_lr).squeeze(-1)
            advantages = torch.zeros_like(self.rewards)
            lastgaelam = torch.zeros(2, dtype=torch.float32, device=self.device)
            for t in reversed(range(self.num_steps)):
                if t == self.num_steps - 1:
                    nextnonterminal = 1.0 - next_done_lr
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - self.dones[t + 1]
                    nextvalues = self.values[t + 1]
                delta = self.rewards[t] + gamma * nextvalues * nextnonterminal - self.values[t]
                lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + self.values
        return advantages, returns


class SharedPPOAgent:
    """双臂独立 8 维 PPO 训练器（左右臂各自维护独立的 ActorCritic 与优化器，梯度互不干扰）。"""

    def __init__(
        self,
        obs_dim: int = 37,
        action_dim: int = 8,
        *,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.0005,
        kl_anchor_coef: float = 0.0,
        min_logstd: float | None = -2.2,
        train_sides: Tuple[str, ...] = ("left", "right"),
        max_grad_norm: float = 0.5,
        update_epochs: int = 8,
        batch_size: int = 128,
        buffer_steps: int = 1024,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.kl_anchor_coef = float(kl_anchor_coef)
        self.min_logstd = min_logstd
        self.train_sides: Tuple[str, ...] = tuple(s for s in ("left", "right") if s in train_sides)
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.batch_size = batch_size

        self.networks: Dict[str, ActorCritic] = {
            "left": ActorCritic(obs_dim, action_dim).to(self.device),
            "right": ActorCritic(obs_dim, action_dim).to(self.device),
        }
        self.anchor_networks: Dict[str, ActorCritic] = {}
        self.optimizers: Dict[str, optim.Adam] = {
            side: optim.Adam(net.parameters(), lr=lr, eps=1e-5) for side, net in self.networks.items()
        }
        # 兼容外部调用如 agent.network.eval()
        self.network = self.networks["left"]
        self.buffer = DualRolloutBuffer(buffer_steps, obs_dim, action_dim, self.device)

    @torch.no_grad()
    def act_pair(
        self, obs: Dict[str, np.ndarray], deterministic: bool = False
    ) -> Tuple[Dict[str, np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """同时为左右两臂使用各自独立网络推理 8 维动作。"""
        obs_l = torch.as_tensor(obs["left"], dtype=torch.float32, device=self.device).unsqueeze(0)
        obs_r = torch.as_tensor(obs["right"], dtype=torch.float32, device=self.device).unsqueeze(0)
        act_l, lp_l, _, val_l = self.networks["left"].get_action_and_value(obs_l, deterministic=deterministic)
        act_r, lp_r, _, val_r = self.networks["right"].get_action_and_value(obs_r, deterministic=deterministic)

        obs_t = torch.cat([obs_l, obs_r], dim=0)
        act_t = torch.cat([act_l, act_r], dim=0)
        logprob_t = torch.cat([lp_l, lp_r], dim=0)
        value_t = torch.cat([val_l, val_r], dim=0)
        return (
            {"left": act_l.squeeze(0).cpu().numpy(), "right": act_r.squeeze(0).cpu().numpy()},
            obs_t,
            act_t,
            logprob_t,
            value_t,
        )

    def reset_critic(self) -> None:
        """切换奖励尺度时重置左右臂 Critic 线性输出头，消除旧价值尺度偏置。"""
        for side, net in self.networks.items():
            _layer_init(net.critic[-1], std=1.0, bias_const=0.0)
            self.optimizers[side].state.clear()

    def snapshot_anchor(self) -> None:
        """保存当前策略快照作为 KL Anchor 参考分布（冻结梯度，防止微调策略漂移）。"""
        self.anchor_networks = {}
        for side, net in self.networks.items():
            anchor = ActorCritic(self.obs_dim, self.action_dim).to(self.device)
            anchor.load_state_dict(net.state_dict())
            anchor.eval()
            for p in anchor.parameters():
                p.requires_grad_(False)
            self.anchor_networks[side] = anchor

    def update(
        self,
        next_obs: Dict[str, np.ndarray],
        next_done: bool,
        *,
        freeze_actor: bool = False,
    ) -> Dict[str, float]:
        """分别使用左右臂各自经验独立计算 GAE 并更新各自的 ActorCritic 网络。"""
        next_obs_t = torch.as_tensor(
            np.stack([next_obs["left"], next_obs["right"]], axis=0),
            dtype=torch.float32,
            device=self.device,
        )
        next_done_t = torch.full((2,), 1.0 if next_done else 0.0, dtype=torch.float32, device=self.device)

        advantages, returns = self.buffer.compute_gae(
            next_obs_t, next_done_t, self.networks, gamma=self.gamma, gae_lambda=self.gae_lambda
        )

        pg_losses, vf_losses, ent_losses, kl_losses = [], [], [], []
        for arm_idx, side in enumerate(("left", "right")):
            if side not in self.train_sides:
                continue
            net = self.networks[side]
            opt = self.optimizers[side]
            anchor_net = self.anchor_networks.get(side) if self.kl_anchor_coef > 0.0 else None

            b_obs = self.buffer.obs[:, arm_idx]
            b_actions = self.buffer.actions[:, arm_idx]
            b_logprobs = self.buffer.logprobs[:, arm_idx]
            b_advantages = advantages[:, arm_idx]
            b_returns = returns[:, arm_idx]
            b_values = self.buffer.values[:, arm_idx]

            total_samples = b_obs.shape[0]
            mb_size = min(self.batch_size, total_samples)
            inds = np.arange(total_samples)

            for _ in range(self.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, total_samples, mb_size):
                    mb_inds = inds[start : start + mb_size]
                    _, newlogprob, entropy, newvalue = net.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_adv = b_advantages[mb_inds]
                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -self.clip_coef, self.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    vf_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                    ent_loss = entropy.mean()
                    kl_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                    if not freeze_actor and anchor_net is not None:
                        cur_mean = net.actor(b_obs[mb_inds])
                        cur_logstd = net.actor_logstd.expand_as(cur_mean)
                        cur_var = torch.exp(2.0 * cur_logstd)
                        with torch.no_grad():
                            anc_mean = anchor_net.actor(b_obs[mb_inds])
                            anc_logstd = anchor_net.actor_logstd.expand_as(anc_mean)
                            anc_var = torch.exp(2.0 * anc_logstd)
                        kl_per_dim = (
                            (cur_logstd - anc_logstd)
                            + (anc_var + (anc_mean - cur_mean) ** 2) / (2.0 * cur_var + 1e-8)
                            - 0.5
                        )
                        kl_loss = kl_per_dim.sum(dim=-1).mean()

                    if freeze_actor:
                        loss = self.vf_coef * vf_loss
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.critic.parameters(), self.max_grad_norm)
                        opt.step()
                    else:
                        loss = (
                            pg_loss
                            - self.ent_coef * ent_loss
                            + self.vf_coef * vf_loss
                            + self.kl_anchor_coef * kl_loss
                        )
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), self.max_grad_norm)
                        opt.step()
                        if self.min_logstd is not None:
                            with torch.no_grad():
                                net.actor_logstd.data.clamp_(min=float(self.min_logstd))

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    ent_losses.append(float(ent_loss.item()))
                    kl_losses.append(float(kl_loss.item()))

        self.buffer.reset()
        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
            "entropy": float(np.mean(ent_losses)) if ent_losses else 0.0,
            "kl_anchor": float(np.mean(kl_losses)) if kl_losses else 0.0,
        }

    def save(self, path: str | Path, *, stage: int = 0, total_steps: int = 0) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "networks": {side: net.state_dict() for side, net in self.networks.items()},
                "optimizers": {side: opt.state_dict() for side, opt in self.optimizers.items()},
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "stage": stage,
                "total_steps": total_steps,
            },
            path,
        )
        # 同步导出纯 NumPy 双臂独立 Actor 权重，供无 PyTorch 的 Studio 侧边栏直接推理
        npz_path = path.with_name(f"{path.stem}_actor.npz")
        arrays: Dict[str, np.ndarray] = {}
        for side, net in self.networks.items():
            for idx, layer in enumerate(net.actor):
                if isinstance(layer, (nn.Linear, nn.LayerNorm)):
                    arrays[f"{side}_l{idx}_w"] = layer.weight.detach().cpu().numpy()
                    arrays[f"{side}_l{idx}_b"] = layer.bias.detach().cpu().numpy()
        np.savez(npz_path, **arrays)

    def load(self, path: str | Path) -> Dict[str, int]:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        if "networks" in ckpt:
            for side, net in self.networks.items():
                net.load_state_dict(ckpt["networks"][side])
            if "optimizers" in ckpt:
                for side, opt in self.optimizers.items():
                    opt.load_state_dict(ckpt["optimizers"][side])
        elif "network" in ckpt:
            for net in self.networks.values():
                net.load_state_dict(ckpt["network"])
        return {
            "stage": int(ckpt.get("stage", 0)),
            "total_steps": int(ckpt.get("total_steps", 0)),
        }
