"""Double DQN: online action selection, target-network action evaluation."""
import numpy as np
import torch
from torch import nn
from .model import QNetwork


def resolve_device(name):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else torch.device(name)


class DQNAgent:
    def __init__(self, device='cpu', lr=5e-4, gamma=0.99, tau=0.005, seed=42):
        self.device = torch.device(device)
        self.gamma, self.tau = gamma, tau
        self.rng = np.random.default_rng(seed)
        self.online = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    @torch.no_grad()
    def act(self, state, epsilon=0.0):
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(4))
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return int(self.online(state).argmax().item())

    def learn(self, batch):
        states, actions, rewards, next_states, terminated = [
            torch.as_tensor(x, device=self.device) for x in batch
        ]
        values = self.online(states).gather(1, actions.long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.online(next_states).argmax(dim=1, keepdim=True)
            next_values = self.target(next_states).gather(1, next_actions).squeeze(1)
            targets = rewards + self.gamma * (1.0 - terminated) * next_values
        loss = self.loss_fn(values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.online.parameters()):
                target.lerp_(online, self.tau)
        return float(loss.item())
