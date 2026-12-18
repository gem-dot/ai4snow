"""Past→token 和 token-conditioned future dynamics 小模型。"""

from __future__ import annotations

import torch
from torch import nn


class ActionPredictor(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 64, codebook_size: int = 16) -> None:
        super().__init__()
        self.gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, codebook_size))

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(past)
        return self.head(hidden[-1])


class ActionConditionedDynamics(nn.Module):
    def __init__(
        self,
        state_dim: int,
        future_frames: int = 15,
        hidden_dim: int = 96,
        codebook_size: int = 16,
        action_dim: int = 16,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.future_frames = future_frames
        self.past_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.action_embedding = nn.Embedding(codebook_size, action_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 192), nn.GELU(),
            nn.Linear(192, future_frames * state_dim),
        )

    def forward(self, past: torch.Tensor, action_token: torch.Tensor) -> torch.Tensor:
        _, hidden = self.past_gru(past)
        action = self.action_embedding(action_token)
        result = self.decoder(torch.cat((hidden[-1], action), dim=-1))
        return result.view(len(result), self.future_frames, self.state_dim)
