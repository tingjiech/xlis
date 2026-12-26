"""Twin Delayed DDPG (TD3) with a uniform replay buffer."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn


def mlp(n_in: int, n_out: int, hidden: int = 64, out_act: nn.Module | None = None) -> nn.Sequential:
    layers = [nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out)]
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class TD3:
    def __init__(self, state_dim: int, action_dim: int, seed: int = 0, gamma: float = 0.95, tau: float = 0.005,
                 lr: float = 1e-3, policy_noise: float = 0.2, noise_clip: float = 0.5, policy_delay: int = 2,
                 capacity: int = 300_000, hidden: int = 64):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.state_dim, self.action_dim = state_dim, action_dim
        self.actor = mlp(state_dim, action_dim, hidden, nn.Tanh())
        self.actor_target = copy.deepcopy(self.actor)
        self.q1, self.q2 = mlp(state_dim + action_dim, 1, hidden), mlp(state_dim + action_dim, 1, hidden)
        self.q1_target, self.q2_target = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.gamma, self.tau = gamma, tau
        self.policy_noise, self.noise_clip, self.policy_delay = policy_noise, noise_clip, policy_delay
        self.buffer = dict(s=np.zeros((capacity, state_dim), np.float32), a=np.zeros((capacity, action_dim), np.float32),
                           r=np.zeros((capacity, 1), np.float32), s2=np.zeros((capacity, state_dim), np.float32),
                           d=np.zeros((capacity, 1), np.float32))
        self.size, self.capacity, self.updates = 0, capacity, 0

    def act(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.actor(torch.as_tensor(state, dtype=torch.float32)[None])[0].numpy()

    def add(self, s, a, r, s2, done) -> None:
        k = len(s)
        idx = (np.arange(k) + self.size) % self.capacity
        for key, v in zip(("s", "a", "r", "s2", "d"), (s, a, r, s2, done)):
            self.buffer[key][idx] = v
        self.size += k

    def update(self, steps: int, batch: int = 256) -> None:
        n = min(self.size, self.capacity)
        for _ in range(steps):
            i = self.rng.integers(0, n, batch)
            b = {k: torch.as_tensor(v[i]) for k, v in self.buffer.items()}
            with torch.no_grad():
                noise = (torch.randn_like(b["a"]) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
                a2 = (self.actor_target(b["s2"]) + noise).clamp(-1, 1)
                x2 = torch.cat([b["s2"], a2], 1)
                target = b["r"] + self.gamma * (1 - b["d"]) * torch.min(self.q1_target(x2), self.q2_target(x2))
            x = torch.cat([b["s"], b["a"]], 1)
            critic_loss = ((self.q1(x) - target) ** 2).mean() + ((self.q2(x) - target) ** 2).mean()
            self.critic_opt.zero_grad()
            critic_loss.backward()
            self.critic_opt.step()
            self.updates += 1
            if self.updates % self.policy_delay == 0:
                actor_loss = -self.q1(torch.cat([b["s"], self.actor(b["s"])], 1)).mean()
                self.actor_opt.zero_grad()
                actor_loss.backward()
                self.actor_opt.step()
                with torch.no_grad():
                    for net, tgt in ((self.actor, self.actor_target), (self.q1, self.q1_target), (self.q2, self.q2_target)):
                        for p, pt in zip(net.parameters(), tgt.parameters()):
                            pt.mul_(1 - self.tau).add_(self.tau * p)
