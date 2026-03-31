import torch
import torch.nn as nn
from torch.distributions import Categorical


class ACNetwork(nn.Module):
    """Actor-critic network with shared backbone."""

    def __init__(self, obs_size=37, action_size=82, hidden_size=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden_size, action_size)
        self.critic_head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        h = self.shared(x)
        logits = self.actor_head(h)
        value = self.critic_head(h).squeeze(-1)
        return logits, value


class ActorCriticAgent:
    def __init__(self, obs_size=37, action_size=82, lr=1e-3):
        self.network = ACNetwork(obs_size, action_size)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=lr)

    def select_action(self, obs, action_mask):
        obs_t = torch.tensor(obs, dtype=torch.float32)
        mask_t = torch.tensor(action_mask, dtype=torch.float32)

        logits, value = self.network(obs_t)

        logits = logits + (mask_t - 1) * 1e9

        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.item(), log_prob, value

    def update(self, log_probs, values, rewards, gamma=0.99):
        if not log_probs:
            return

        n = min(len(log_probs), len(rewards))
        if n == 0:
            return

        log_probs = log_probs[:n]
        values = values[:n]
        rewards = rewards[:n]

        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns_t = torch.tensor(returns, dtype=torch.float32)

        if returns_t.std() > 1e-8:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)

        log_probs_t = torch.stack(log_probs)
        values_t = torch.stack(values)

        advantage = returns_t - values_t.detach()

        actor_loss = -(log_probs_t * advantage).sum()
        critic_loss = (advantage ** 2).sum()
        total_loss = actor_loss + 0.5 * critic_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        self.optimizer.step()
