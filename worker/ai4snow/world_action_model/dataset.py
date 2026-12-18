"""SkiState-v0 的视频级切分和固定时窗数据集。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset


QUALITY_WEIGHTS = np.asarray([0.1, 0.5, 1.0], dtype=np.float32)


@dataclass(frozen=True)
class VideoSequence:
    video_id: str
    state: np.ndarray
    timestamps: np.ndarray
    quality_mask: np.ndarray


def load_sequences(path: str | Path) -> dict[str, VideoSequence]:
    payload = np.load(Path(path), allow_pickle=False)
    states = payload["states"].astype(np.float32)
    timestamps = payload["timestamps"].astype(np.float64)
    quality = payload["quality_mask"].astype(np.int8)
    video_ids = payload["video_ids"].astype(str)
    offsets = payload["video_offsets"].astype(np.int64)
    result: dict[str, VideoSequence] = {}
    for index, video_id in enumerate(video_ids):
        start, stop = int(offsets[index]), int(offsets[index + 1])
        result[video_id] = VideoSequence(video_id, states[start:stop], timestamps[start:stop], quality[start:stop])
    return result


def normalization_stats(sequences: dict[str, VideoSequence], video_ids: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
    train = np.concatenate([sequences[video_id].state for video_id in video_ids], axis=0)
    mean = train.mean(axis=0).astype(np.float32)
    std = train.std(axis=0).astype(np.float32)
    std = np.maximum(std, 1e-3)
    return mean, std


class SkiWindowDataset(Dataset):
    def __init__(
        self,
        sequences: dict[str, VideoSequence],
        video_ids: Iterable[str],
        mean: np.ndarray,
        std: np.ndarray,
        *,
        context: int = 30,
        future: int = 15,
        stride: int = 3,
    ) -> None:
        self.sequences = sequences
        self.video_ids = tuple(video_ids)
        self.mean = mean
        self.std = std
        self.context = int(context)
        self.future = int(future)
        self.index: list[tuple[str, int]] = []
        for video_id in self.video_ids:
            length = len(sequences[video_id].state)
            self.index.extend((video_id, start) for start in range(0, length - context - future + 1, stride))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        video_id, start = self.index[index]
        sequence = self.sequences[video_id]
        split = start + self.context
        stop = split + self.future
        normalized = (sequence.state[start:stop] - self.mean) / self.std
        return {
            "past": torch.from_numpy(normalized[: self.context].astype(np.float32)),
            "future": torch.from_numpy(normalized[self.context :].astype(np.float32)),
            "future_quality": torch.from_numpy(QUALITY_WEIGHTS[sequence.quality_mask[split:stop]]),
            "video_id": video_id,
            "start": start,
            "dataset_index": index,
        }


def constant_velocity(past_state: np.ndarray, future_frames: int = 15, velocity_frames: int = 5) -> np.ndarray:
    """用过去最后几帧的平均差分线性外推全部 state channel。"""
    if len(past_state) < 2:
        return np.repeat(past_state[-1:], future_frames, axis=0)
    count = min(velocity_frames, len(past_state) - 1)
    slope = np.diff(past_state[-(count + 1):], axis=0).mean(axis=0)
    steps = np.arange(1, future_frames + 1, dtype=np.float32)[:, None]
    return past_state[-1:] + steps * slope[None, :]
