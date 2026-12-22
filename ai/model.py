import torch
from torch import nn


class Driver(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 32), nn.ReLU(),
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1), nn.Tanh())

    def forward(self, x):
        # x holds 5 sensors (0 to 1); add right-minus-left differences
        diff = torch.stack([x[:, 4] - x[:, 0], x[:, 3] - x[:, 1]], dim=1)
        return self.net(torch.cat([x, diff], dim=1)).squeeze(1)