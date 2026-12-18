"""与 v1 Dynamics 参数规模匹配的 Past-only 公平消融。"""

from __future__ import annotations

import torch
from torch import nn


FUTURE_FRAMES = 15
ACTION_SLOTS = 3
ACTION_DIM = 16


class PastOnlyDynamics(nn.Module):
    """只读取 Past；以 learned null context 替换 v1 的三个 action embeddings。"""

    def __init__(self, state_dim: int, hidden_dim: int = 96, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.past_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.null_action_context = nn.Parameter(torch.zeros(ACTION_SLOTS * action_dim))
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + ACTION_SLOTS * action_dim, 192),
            nn.GELU(),
            nn.Linear(192, FUTURE_FRAMES * state_dim),
        )

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        _, hidden = self.past_gru(past)
        null_context = self.null_action_context[None, :].expand(len(past), -1)
        result = self.decoder(torch.cat((hidden[-1], null_context), dim=-1))
        return result.view(len(result), FUTURE_FRAMES, self.state_dim)


def initialize_from_action_dynamics(past_only: PastOnlyDynamics, action_dynamics: nn.Module) -> None:
    """复制 v1 Dynamics；null context 初始化为平均 action embedding 的三个槽。"""
    past_only.past_gru.load_state_dict(action_dynamics.past_gru.state_dict())
    past_only.decoder.load_state_dict(action_dynamics.decoder.state_dict())
    with torch.no_grad():
        mean_action = action_dynamics.action_embedding.weight.mean(dim=0)
        past_only.null_action_context.copy_(mean_action.repeat(ACTION_SLOTS))
