import torch
import torch.nn as nn

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, target_dim, use_batch_norm=True):
        super(ProjectionHead, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, target_dim),
            nn.BatchNorm1d(target_dim) if use_batch_norm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(target_dim, target_dim) # 通常两层线性层效果更好
        )

    def forward(self, x):
        return self.net(x)