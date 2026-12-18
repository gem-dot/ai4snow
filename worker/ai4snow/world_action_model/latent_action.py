"""小型 transition encoder + VQ codebook + transition decoder。"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class TransitionEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 64, latent_dim: int = 16) -> None:
        super().__init__()
        self.past_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.transition_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))

    def summaries(self, past: torch.Tensor, future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, past_hidden = self.past_gru(past)
        # 对 future-last_observed 的序列编码，避免 token 只复制当前 pose。
        transition = future - past[:, -1:, :]
        _, transition_hidden = self.transition_gru(transition)
        return past_hidden[-1], transition_hidden[-1]

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        past_summary, future_summary = self.summaries(past, future)
        return self.to_latent(future_summary), past_summary


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int = 16, latent_dim: int = 16, beta: float = 0.25) -> None:
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.beta = float(beta)
        self.embedding = nn.Embedding(codebook_size, latent_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        distances = (
            latent.pow(2).sum(dim=1, keepdim=True)
            + self.embedding.weight.pow(2).sum(dim=1)[None, :]
            - 2.0 * latent @ self.embedding.weight.t()
        )
        indices = distances.argmin(dim=1)
        quantized = self.embedding(indices)
        codebook_loss = F.mse_loss(quantized, latent.detach())
        commitment_loss = F.mse_loss(latent, quantized.detach())
        straight_through = latent + (quantized - latent).detach()
        # 软分配的 batch usage 正则是标准防 collapse 手段；不改写真实 hard-token 统计。
        probabilities = torch.softmax(-distances / 0.25, dim=1).mean(dim=0)
        diversity_loss = torch.sum(probabilities * torch.log(probabilities.clamp_min(1e-8))) + math.log(self.codebook_size)
        return {
            "quantized": straight_through,
            "indices": indices,
            "vq_loss": codebook_loss + self.beta * commitment_loss,
            "diversity_loss": diversity_loss,
            "distances": distances,
        }


class TransitionDecoder(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, future_frames: int, state_dim: int) -> None:
        super().__init__()
        self.future_frames = future_frames
        self.state_dim = state_dim
        self.network = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim, 128), nn.GELU(), nn.Linear(128, future_frames * state_dim)
        )

    def forward(self, past_summary: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        result = self.network(torch.cat((past_summary, quantized), dim=-1))
        return result.view(len(result), self.future_frames, self.state_dim)
