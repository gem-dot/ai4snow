"""固定长度 action chunk 的唯一索引与统计定义。"""

from __future__ import annotations

import numpy as np
import torch


ACTION_CHUNK = 6
FUTURE_FRAMES = 15
NUM_ACTION_CHUNKS = 3
TARGET_FPS = 30.0


def chunk_slices(future_frames: int = FUTURE_FRAMES, chunk_size: int = ACTION_CHUNK) -> tuple[tuple[int, int], ...]:
    """确定性地将 future=15 切成 6+6+3，不改变 horizon。"""
    return tuple((start, min(start + chunk_size, future_frames)) for start in range(0, future_frames, chunk_size))


def chunk_frame_mask(
    future_frames: int = FUTURE_FRAMES,
    chunk_size: int = ACTION_CHUNK,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    slices = chunk_slices(future_frames, chunk_size)
    mask = torch.zeros((len(slices), chunk_size), dtype=torch.float32, device=device)
    for index, (start, stop) in enumerate(slices):
        mask[index, : stop - start] = 1.0
    return mask


def split_future_chunks(future: torch.Tensor, past_last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 padded chunks、有效帧 mask 和每个 chunk 的 transition reference。

    最后 3 帧 chunk 补零，但 GRU 和 loss 通过 mask/length 完全忽略 padding。
    """
    if future.ndim != 3 or future.shape[1] != FUTURE_FRAMES:
        raise ValueError(f"future shape 必须为 [B,{FUTURE_FRAMES},D]，实际为 {tuple(future.shape)}")
    batch, _, state_dim = future.shape
    chunks = future.new_zeros((batch, NUM_ACTION_CHUNKS, ACTION_CHUNK, state_dim))
    references = []
    for index, (start, stop) in enumerate(chunk_slices()):
        chunks[:, index, : stop - start] = future[:, start:stop]
        references.append(past_last if start == 0 else future[:, start - 1])
    mask = chunk_frame_mask(device=future.device)
    return chunks, mask, torch.stack(references, dim=1)


def expand_chunk_tokens(
    tokens: np.ndarray,
    future_frames: int = FUTURE_FRAMES,
    chunk_size: int = ACTION_CHUNK,
) -> np.ndarray:
    """将每个 chunk token 对齐到对应 future frame，结果严格为 6+6+3。"""
    tokens = np.asarray(tokens)
    if tokens.shape[-1] != len(chunk_slices(future_frames, chunk_size)):
        raise ValueError("token 数与 action chunks 不一致")
    expanded = [np.repeat(tokens[..., index:index + 1], stop - start, axis=-1) for index, (start, stop) in enumerate(chunk_slices(future_frames, chunk_size))]
    return np.concatenate(expanded, axis=-1)


def token_run_lengths(frame_tokens: np.ndarray, fps: float = TARGET_FPS) -> dict[str, object]:
    """按 frame-expanded timeline 计算 run-length，视频边界应由调用方分别处理。"""
    values = np.asarray(frame_tokens, dtype=np.int64).reshape(-1)
    if values.size == 0:
        empty = {"mean": None, "median": None, "p25": None, "p75": None, "p95": None}
        return {"frames": empty, "seconds": empty, "runs": []}
    boundaries = np.flatnonzero(np.diff(values) != 0) + 1
    runs = np.diff(np.concatenate(([0], boundaries, [len(values)]))).astype(np.int64)
    def summary(scale: float) -> dict[str, float]:
        scaled = runs.astype(np.float64) * scale
        return {
            "mean": float(np.mean(scaled)), "median": float(np.median(scaled)),
            "p25": float(np.percentile(scaled, 25)), "p75": float(np.percentile(scaled, 75)),
            "p95": float(np.percentile(scaled, 95)),
        }
    return {"frames": summary(1.0), "seconds": summary(1.0 / fps), "runs": runs.tolist()}


def switches_per_second(frame_tokens: np.ndarray, fps: float = TARGET_FPS) -> float:
    values = np.asarray(frame_tokens).reshape(-1)
    if len(values) < 2:
        return 0.0
    duration = len(values) / fps
    return float(np.sum(values[1:] != values[:-1]) / max(duration, 1e-8))
