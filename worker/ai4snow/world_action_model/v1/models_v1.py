"""v0 尺寸保持不变的 chunk-token 最小兼容模型。"""

from __future__ import annotations

import torch
from torch import nn

from chunk_action import ACTION_CHUNK, FUTURE_FRAMES, NUM_ACTION_CHUNKS, split_future_chunks


class ChunkTransitionEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 64, latent_dim: int = 16) -> None:
        super().__init__()
        self.past_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.transition_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.to_latent = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, past_hidden = self.past_gru(past)
        chunks, mask, references = split_future_chunks(future, past[:, -1])
        transitions = (chunks - references[:, :, None, :]) * mask[None, :, :, None]
        batch, chunk_count, chunk_size, state_dim = transitions.shape
        output, _ = self.transition_gru(transitions.reshape(batch * chunk_count, chunk_size, state_dim))
        lengths = mask.sum(dim=1).long() - 1
        gather_index = lengths[None, :, None, None].expand(batch, chunk_count, 1, output.shape[-1]).reshape(batch * chunk_count, 1, output.shape[-1])
        summary = output.gather(1, gather_index).squeeze(1).reshape(batch, chunk_count, -1)
        latent = self.to_latent(summary)
        # 低维 motion signature 只用于“相似 transition 才连续”的正则权重。
        selected = torch.cat((transitions[..., :34], transitions[..., 119:131]), dim=-1)
        signature = selected.sum(dim=2) / mask.sum(dim=1)[None, :, None]
        return latent, past_hidden[-1], signature


def quantize_chunks(quantizer: nn.Module, latent: torch.Tensor) -> dict[str, torch.Tensor]:
    batch, chunks, latent_dim = latent.shape
    result = quantizer(latent.reshape(batch * chunks, latent_dim))
    return {
        **result,
        "quantized": result["quantized"].reshape(batch, chunks, latent_dim),
        "indices": result["indices"].reshape(batch, chunks),
        "distances": result["distances"].reshape(batch, chunks, -1),
    }


def temporal_regularizers(latent: torch.Tensor, distances: torch.Tensor, signature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    signature_distance = (signature[:, 1:] - signature[:, :-1]).pow(2).mean(dim=-1)
    similarity = torch.exp(-signature_distance).detach()
    latent_jump = (latent[:, 1:] - latent[:, :-1]).pow(2).mean(dim=-1)
    continuity = (similarity * latent_jump).mean()
    probabilities = torch.softmax(-distances / 0.25, dim=-1)
    switch_probability = 1.0 - (probabilities[:, 1:] * probabilities[:, :-1]).sum(dim=-1)
    switch = (similarity * switch_probability).mean()
    return continuity, switch


class ChunkTransitionDecoder(nn.Module):
    def __init__(self, hidden_dim: int, latent_dim: int, state_dim: int) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.network = nn.Sequential(
            nn.Linear(hidden_dim + NUM_ACTION_CHUNKS * latent_dim, 128),
            nn.GELU(),
            nn.Linear(128, FUTURE_FRAMES * state_dim),
        )

    def forward(self, past_summary: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        action_sequence = quantized.reshape(len(quantized), -1)
        result = self.network(torch.cat((past_summary, action_sequence), dim=-1))
        return result.view(len(result), FUTURE_FRAMES, self.state_dim)


class ChunkActionPredictor(nn.Module):
    """Inference API 只接受 past；结构上无法读取 future。"""

    def __init__(self, state_dim: int, hidden_dim: int = 64, codebook_size: int = 16) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, NUM_ACTION_CHUNKS * codebook_size),
        )

    def forward(self, past: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(past)
        return self.head(hidden[-1]).view(len(past), NUM_ACTION_CHUNKS, self.codebook_size)


class ChunkActionConditionedDynamics(nn.Module):
    """保留 v0 的 GRU/hidden/layer 数；按顺序拼接 3 个 token，不做平均。"""

    def __init__(self, state_dim: int, hidden_dim: int = 96, codebook_size: int = 16, action_dim: int = 16) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.past_gru = nn.GRU(state_dim, hidden_dim, batch_first=True)
        self.action_embedding = nn.Embedding(codebook_size, action_dim)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + NUM_ACTION_CHUNKS * action_dim, 192),
            nn.GELU(),
            nn.Linear(192, FUTURE_FRAMES * state_dim),
        )

    def forward(self, past: torch.Tensor, action_tokens: torch.Tensor) -> torch.Tensor:
        if action_tokens.shape != (len(past), NUM_ACTION_CHUNKS):
            raise ValueError(f"action token shape 应为 [B,{NUM_ACTION_CHUNKS}]")
        _, hidden = self.past_gru(past)
        ordered_actions = self.action_embedding(action_tokens).reshape(len(past), -1)
        result = self.decoder(torch.cat((hidden[-1], ordered_actions), dim=-1))
        return result.view(len(result), FUTURE_FRAMES, self.state_dim)


def initialize_expanded_decoder(new_network: nn.Sequential, old_network: nn.Sequential, hidden_dim: int, latent_dim: int) -> None:
    """从 v0 初始化相同层；把原 action 权重平均复制到 3 个有序槽。"""
    with torch.no_grad():
        new_network[0].weight[:, :hidden_dim].copy_(old_network[0].weight[:, :hidden_dim])
        old_action = old_network[0].weight[:, hidden_dim:hidden_dim + latent_dim]
        for chunk in range(NUM_ACTION_CHUNKS):
            start = hidden_dim + chunk * latent_dim
            new_network[0].weight[:, start:start + latent_dim].copy_(old_action / NUM_ACTION_CHUNKS)
        new_network[0].bias.copy_(old_network[0].bias)
        new_network[2].weight.copy_(old_network[2].weight)
        new_network[2].bias.copy_(old_network[2].bias)
