"""Train one fair Posterior-action-conditioned Dynamics configuration."""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

V21_DIR = Path(__file__).resolve().parent
V2_DIR = V21_DIR.parent / "v2"
V1_DIR = V21_DIR.parent / "v1"
ROOT_DIR = V21_DIR.parent
sys.path[:0] = [str(V21_DIR), str(V2_DIR), str(V1_DIR), str(ROOT_DIR)]

from dataset import SkiWindowDataset, load_sequences, normalization_stats
from evaluate_v1 import load_models
from models_v1 import ChunkActionConditionedDynamics
from posterior import posterior_action_tokens
from train_v0 import acceleration_match_loss, select_device, velocity_loss, weighted_mse

TRAIN_VIDEOS = ("test1", "test2", "test3")
VALIDATION_VIDEOS = ("test5",)
SEED = 20260824


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


@torch.no_grad()
def assign_posterior(loader: DataLoader, models: dict[str, torch.nn.Module], device: torch.device, count: int) -> torch.Tensor:
    labels = torch.empty((count, 3), dtype=torch.long)
    for batch in loader:
        labels[batch["dataset_index"].long()] = posterior_action_tokens(
            batch["past"].to(device), batch["future"].to(device), models["encoder"], models["quantizer"]
        ).cpu()
    return labels


@torch.no_grad()
def validation_loss(loader: DataLoader, model: ChunkActionConditionedDynamics, labels: torch.Tensor, device: torch.device) -> float:
    model.eval(); losses = []
    for batch in loader:
        tokens = labels[batch["dataset_index"].long()].to(device)
        prediction = model(batch["past"].to(device), tokens)
        losses.append(float(weighted_mse(prediction, batch["future"].to(device), batch["future_quality"].to(device)).cpu()))
    return float(np.mean(losses))


def train(args: argparse.Namespace) -> Path:
    total_start = time.perf_counter(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = select_device(args.device); load_start = time.perf_counter()
    sequences = load_sequences(args.dataset)
    v1_checkpoint, frozen = load_models(args.v1_checkpoint, device)
    mean, std = normalization_stats(sequences, TRAIN_VIDEOS)
    np.testing.assert_allclose(mean, v1_checkpoint["mean"].numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(std, v1_checkpoint["std"].numpy(), rtol=0, atol=0)
    if tuple(v1_checkpoint["train_videos"]) != TRAIN_VIDEOS or tuple(v1_checkpoint["validation_videos"]) != VALIDATION_VIDEOS:
        raise ValueError("v1 split does not match fixed v2.1 split")
    train_data = SkiWindowDataset(sequences, TRAIN_VIDEOS, mean, std, stride=args.stride)
    val_data = SkiWindowDataset(sequences, VALIDATION_VIDEOS, mean, std, stride=args.stride)
    train_ordered = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)
    val_ordered = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    train_labels = assign_posterior(train_ordered, frozen, device, len(train_data))
    val_labels = assign_posterior(val_ordered, frozen, device, len(val_data))
    for name in ("encoder", "quantizer"):
        frozen[name].eval()
        for parameter in frozen[name].parameters(): parameter.requires_grad_(False)
    dataset_loading_s = time.perf_counter() - load_start

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    model = ChunkActionConditionedDynamics(int(v1_checkpoint["state_dim"]), 96, 16, 16)
    model.load_state_dict(v1_checkpoint["dynamics"]); model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    best_loss, best_state, best_epoch = float("inf"), None, None; history = []
    training_start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train(); epoch_values = []
        for batch in train_loader:
            past = batch["past"].to(device); future = batch["future"].to(device); quality = batch["future_quality"].to(device)
            tokens = train_labels[batch["dataset_index"].long()].to(device)
            prediction = model(past, tokens)
            future_loss = weighted_mse(prediction, future, quality)
            vel_loss = velocity_loss(prediction, future, quality)
            smooth_loss = acceleration_match_loss(prediction, future, quality)
            loss = future_loss + args.velocity_weight * vel_loss + args.smoothness_weight * smooth_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            epoch_values.append((float(loss.detach().cpu()), float(future_loss.detach().cpu())))
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            val_loss = validation_loss(val_ordered, model, val_labels, device)
            row = {"epoch": epoch + 1, "loss": float(np.mean([value[0] for value in epoch_values])), "future": float(np.mean([value[1] for value in epoch_values])), "val_future": val_loss}
            history.append(row); print("POSTERIOR", json.dumps(row))
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch + 1
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("no posterior checkpoint selected")
    model.load_state_dict(best_state); training_s = time.perf_counter() - training_start

    args.output_dir.mkdir(parents=True, exist_ok=True); checkpoint_path = args.output_dir / "posterior_conditioned_dynamics.pt"
    torch.save({
        "schema": "Ski-WAM-v2.1-posterior-conditioned", "seed": args.seed, "device_used": str(device),
        "context_frames": 30, "future_frames": 15, "action_chunk": 6, "chunk_layout": [6, 6, 3],
        "codebook_size": 16, "latent_dim": 16, "state_dim": int(v1_checkpoint["state_dim"]),
        "train_videos": TRAIN_VIDEOS, "validation_videos": VALIDATION_VIDEOS,
        "mean": torch.from_numpy(mean), "std": torch.from_numpy(std), "dynamics": model.state_dict(),
        "posterior_encoder_frozen": True, "codebook_frozen": True,
        "posterior_source_checkpoint": str(args.v1_checkpoint.resolve()), "best_epoch": best_epoch,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()), "args": vars(args),
    }, checkpoint_path)
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    runtime = {
        "dataset_and_posterior_assignment_s": dataset_loading_s, "training_s": training_s,
        "train_process_total_s": time.perf_counter() - total_start, "peak_process_memory_mb": _peak_rss_mb(),
        "device": str(device), "train_windows": len(train_data), "validation_windows": len(val_data),
    }
    (args.output_dir / "runtime_training.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(checkpoint_path), "best_epoch": best_epoch, "runtime": runtime}, indent=2)); return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train frozen-posterior-conditioned Ski-WAM Dynamics")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v1-checkpoint", type=Path, default=ROOT_DIR / "output" / "v1" / "model" / "ski_wam_v1.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "v2_1" / "model")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--seed", type=int, default=SEED); parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=3); parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=8e-4); parser.add_argument("--velocity-weight", type=float, default=0.25)
    parser.add_argument("--smoothness-weight", type=float, default=0.02)
    return parser.parse_args()


if __name__ == "__main__": train(parse_args())

