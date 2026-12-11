"""Neural network estimating one action value per discrete action."""
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, state_dim=8, action_dim=4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, state):
        return self.layers(state)
