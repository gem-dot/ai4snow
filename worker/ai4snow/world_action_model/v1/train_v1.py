"""Ski-WAM v1 单一主配置训练：ACTION_CHUNK=6, K=16。"""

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
from torch import nn
from torch.utils.data import DataLoader

V1_DIR = Path(__file__).resolve().parent
ROOT_DIR = V1_DIR.parent
sys.path[:0] = [str(V1_DIR), str(ROOT_DIR)]

from chunk_action import ACTION_CHUNK, FUTURE_FRAMES, NUM_ACTION_CHUNKS
from dataset import SkiWindowDataset, load_sequences, normalization_stats
from dynamics import ActionConditionedDynamics, ActionPredictor
from latent_action import TransitionDecoder, TransitionEncoder, VectorQuantizer
from models_v1 import (
    ChunkActionConditionedDynamics, ChunkActionPredictor, ChunkTransitionDecoder,
    ChunkTransitionEncoder, initialize_expanded_decoder, quantize_chunks,
    temporal_regularizers,
)
from train_v0 import acceleration_match_loss, select_device, velocity_loss, weighted_mse


TRAIN_VIDEOS = ("test1", "test2", "test3")
VALIDATION_VIDEOS = ("test5",)
CONTEXT = 30
CODEBOOK_SIZE = 16
LATENT_DIM = 16
SEED = 20260824


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS 返回 bytes，Linux 返回 KiB。
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def initialize_from_v0(
    checkpoint_path: Path,
    encoder: ChunkTransitionEncoder,
    quantizer: VectorQuantizer,
    transition_decoder: ChunkTransitionDecoder,
    predictor: ChunkActionPredictor,
    dynamics: ChunkActionConditionedDynamics,
    state_dim: int,
) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    old_encoder = TransitionEncoder(state_dim, 64, LATENT_DIM)
    old_encoder.load_state_dict(checkpoint["encoder"])
    encoder.load_state_dict(old_encoder.state_dict())
    quantizer.load_state_dict(checkpoint["quantizer"])

    old_transition_decoder = TransitionDecoder(64, LATENT_DIM, FUTURE_FRAMES, state_dim)
    old_transition_decoder.load_state_dict(checkpoint["transition_decoder"])
    initialize_expanded_decoder(transition_decoder.network, old_transition_decoder.network, 64, LATENT_DIM)

    old_predictor = ActionPredictor(state_dim, 64, CODEBOOK_SIZE)
    old_predictor.load_state_dict(checkpoint["predictor"])
    predictor.gru.load_state_dict(old_predictor.gru.state_dict())
    predictor.head[0].load_state_dict(old_predictor.head[0].state_dict())
    with torch.no_grad():
        for chunk in range(NUM_ACTION_CHUNKS):
            start = chunk * CODEBOOK_SIZE
            predictor.head[2].weight[start:start + CODEBOOK_SIZE].copy_(old_predictor.head[2].weight)
            predictor.head[2].bias[start:start + CODEBOOK_SIZE].copy_(old_predictor.head[2].bias)

    old_dynamics = ActionConditionedDynamics(state_dim, FUTURE_FRAMES, 96, CODEBOOK_SIZE, LATENT_DIM)
    old_dynamics.load_state_dict(checkpoint["dynamics"])
    dynamics.past_gru.load_state_dict(old_dynamics.past_gru.state_dict())
    dynamics.action_embedding.load_state_dict(old_dynamics.action_embedding.state_dict())
    initialize_expanded_decoder(dynamics.decoder, old_dynamics.decoder, 96, LATENT_DIM)


@torch.no_grad()
def assign_tokens(loader: DataLoader, encoder: nn.Module, quantizer: nn.Module, device: torch.device, count: int) -> torch.Tensor:
    labels = torch.empty((count, NUM_ACTION_CHUNKS), dtype=torch.long)
    encoder.eval(); quantizer.eval()
    for batch in loader:
        latent, _, _ = encoder(batch["past"].to(device), batch["future"].to(device))
        labels[batch["dataset_index"].long()] = quantize_chunks(quantizer, latent)["indices"].cpu()
    return labels


@torch.no_grad()
def validation_loss(loader: DataLoader, predictor: nn.Module, dynamics: nn.Module, labels: torch.Tensor, device: torch.device) -> dict[str, float]:
    predictor.eval(); dynamics.eval()
    losses, accuracies = [], []
    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        quality = batch["future_quality"].to(device)
        oracle = labels[batch["dataset_index"].long()].to(device)
        predicted = predictor(past).argmax(dim=-1)
        prediction = dynamics(past, predicted)
        losses.append(float(weighted_mse(prediction, future, quality).cpu()))
        accuracies.append(float((predicted == oracle).float().mean().cpu()))
    return {"future_state_loss": float(np.mean(losses)), "action_accuracy": float(np.mean(accuracies))}


def train(args: argparse.Namespace) -> Path:
    total_start = time.perf_counter()
    seed_everything(args.seed)
    device = select_device(args.device)
    load_start = time.perf_counter()
    sequences = load_sequences(args.dataset)
    mean, std = normalization_stats(sequences, TRAIN_VIDEOS)
    train_data = SkiWindowDataset(sequences, TRAIN_VIDEOS, mean, std, stride=args.stride)
    val_data = SkiWindowDataset(sequences, VALIDATION_VIDEOS, mean, std, stride=args.stride)
    dataset_loading_s = time.perf_counter() - load_start
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    train_ordered = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)
    val_ordered = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    state_dim = int(mean.shape[0])

    encoder = ChunkTransitionEncoder(state_dim, 64, LATENT_DIM)
    quantizer = VectorQuantizer(CODEBOOK_SIZE, LATENT_DIM)
    transition_decoder = ChunkTransitionDecoder(64, LATENT_DIM, state_dim)
    predictor = ChunkActionPredictor(state_dim, 64, CODEBOOK_SIZE)
    dynamics = ChunkActionConditionedDynamics(state_dim, 96, CODEBOOK_SIZE, LATENT_DIM)
    initialize_from_v0(args.v0_checkpoint, encoder, quantizer, transition_decoder, predictor, dynamics, state_dim)
    encoder.to(device); quantizer.to(device); transition_decoder.to(device); predictor.to(device); dynamics.to(device)

    vq_optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(quantizer.parameters()) + list(transition_decoder.parameters()),
        lr=args.learning_rate, weight_decay=1e-4,
    )
    history: dict[str, list[dict[str, float]]] = {"vq": [], "dynamics": []}
    training_start = time.perf_counter()
    for epoch in range(args.vq_epochs):
        encoder.train(); quantizer.train(); transition_decoder.train()
        epoch_values = []
        for batch in train_loader:
            past = batch["past"].to(device); future = batch["future"].to(device); quality = batch["future_quality"].to(device)
            latent, past_summary, signature = encoder(past, future)
            quantized = quantize_chunks(quantizer, latent)
            reconstruction = transition_decoder(past_summary, quantized["quantized"])
            reconstruction_loss = weighted_mse(reconstruction, future, quality)
            continuity_loss, switch_loss = temporal_regularizers(latent, quantized["distances"], signature)
            loss = (
                reconstruction_loss + quantized["vq_loss"]
                + args.diversity_weight * quantized["diversity_loss"]
                + args.continuity_weight * continuity_loss
                + args.switch_weight * switch_loss
            )
            vq_optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(transition_decoder.parameters()), 1.0)
            vq_optimizer.step()
            epoch_values.append((float(loss.detach().cpu()), float(reconstruction_loss.detach().cpu()), float(continuity_loss.detach().cpu()), float(switch_loss.detach().cpu())))
        if epoch % 10 == 0 or epoch == args.vq_epochs - 1:
            labels_now = assign_tokens(train_ordered, encoder, quantizer, device, len(train_data))
            counts_now = torch.bincount(labels_now.reshape(-1), minlength=CODEBOOK_SIZE)
            row = {
                "epoch": epoch + 1, "loss": float(np.mean([v[0] for v in epoch_values])),
                "reconstruction": float(np.mean([v[1] for v in epoch_values])),
                "continuity": float(np.mean([v[2] for v in epoch_values])),
                "switch": float(np.mean([v[3] for v in epoch_values])),
                "active_tokens": int((counts_now > 0).sum()), "max_token_share": float(counts_now.max() / counts_now.sum()),
            }
            history["vq"].append(row); print("VQ1", json.dumps(row))

    for module in (encoder, quantizer, transition_decoder):
        module.eval()
        for parameter in module.parameters(): parameter.requires_grad_(False)
    train_labels = assign_tokens(train_ordered, encoder, quantizer, device, len(train_data))
    val_labels = assign_tokens(val_ordered, encoder, quantizer, device, len(val_data))
    counts = torch.bincount(train_labels.reshape(-1), minlength=CODEBOOK_SIZE).float()
    class_weight = torch.where(counts > 0, counts.sum().sqrt() / counts.clamp_min(1).sqrt(), torch.zeros_like(counts))
    if class_weight.sum() > 0: class_weight = class_weight / class_weight[class_weight > 0].mean()
    class_weight = class_weight.to(device)
    dynamics_optimizer = torch.optim.AdamW(list(predictor.parameters()) + list(dynamics.parameters()), lr=args.learning_rate, weight_decay=1e-4)
    best_loss, best_states = float("inf"), None
    for epoch in range(args.dynamics_epochs):
        predictor.train(); dynamics.train(); epoch_values = []
        for batch in train_loader:
            past = batch["past"].to(device); future = batch["future"].to(device); quality = batch["future_quality"].to(device)
            tokens = train_labels[batch["dataset_index"].long()].to(device)
            logits = predictor(past); prediction = dynamics(past, tokens)
            future_loss = weighted_mse(prediction, future, quality)
            vel_loss = velocity_loss(prediction, future, quality)
            smooth_loss = acceleration_match_loss(prediction, future, quality)
            action_loss = nn.functional.cross_entropy(logits.reshape(-1, CODEBOOK_SIZE), tokens.reshape(-1), weight=class_weight)
            loss = future_loss + args.velocity_weight * vel_loss + args.action_weight * action_loss + args.smoothness_weight * smooth_loss
            dynamics_optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(predictor.parameters()) + list(dynamics.parameters()), 1.0)
            dynamics_optimizer.step()
            epoch_values.append((float(loss.detach().cpu()), float(future_loss.detach().cpu()), float(action_loss.detach().cpu())))
        if epoch % 10 == 0 or epoch == args.dynamics_epochs - 1:
            validation = validation_loss(val_ordered, predictor, dynamics, val_labels, device)
            row = {
                "epoch": epoch + 1, "loss": float(np.mean([v[0] for v in epoch_values])),
                "future": float(np.mean([v[1] for v in epoch_values])), "action": float(np.mean([v[2] for v in epoch_values])),
                "val_future": validation["future_state_loss"], "val_action_accuracy": validation["action_accuracy"],
            }
            history["dynamics"].append(row); print("DYN1", json.dumps(row))
            if row["val_future"] < best_loss:
                best_loss = row["val_future"]
                best_states = {
                    "predictor": {key: value.detach().cpu().clone() for key, value in predictor.state_dict().items()},
                    "dynamics": {key: value.detach().cpu().clone() for key, value in dynamics.state_dict().items()},
                    "epoch": epoch + 1,
                }
    if best_states is not None:
        predictor.load_state_dict(best_states["predictor"]); dynamics.load_state_dict(best_states["dynamics"])
    training_s = time.perf_counter() - training_start

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "ski_wam_v1.pt"
    checkpoint = {
        "schema": "Ski-WAM-v1", "seed": args.seed, "device_used": str(device),
        "context_frames": CONTEXT, "future_frames": FUTURE_FRAMES, "action_chunk": ACTION_CHUNK,
        "chunk_layout": [6, 6, 3], "codebook_size": CODEBOOK_SIZE, "latent_dim": LATENT_DIM,
        "state_dim": state_dim, "train_videos": TRAIN_VIDEOS, "validation_videos": VALIDATION_VIDEOS,
        "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
        "encoder": encoder.state_dict(), "quantizer": quantizer.state_dict(),
        "transition_decoder": transition_decoder.state_dict(), "predictor": predictor.state_dict(), "dynamics": dynamics.state_dict(),
        "best_dynamics_epoch": None if best_states is None else best_states["epoch"],
        "train_token_counts": torch.bincount(train_labels.reshape(-1), minlength=CODEBOOK_SIZE),
        "initialized_from_v0": str(args.v0_checkpoint.resolve()), "args": vars(args),
    }
    torch.save(checkpoint, checkpoint_path)
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    runtime = {
        "dataset_loading_s": dataset_loading_s, "training_s": training_s,
        "train_process_total_s": time.perf_counter() - total_start, "peak_process_memory_mb": _peak_rss_mb(),
        "device": str(device), "train_windows": len(train_data), "validation_windows": len(val_data),
    }
    (args.output_dir / "runtime_train.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(f"saved={checkpoint_path} runtime={json.dumps(runtime)}")
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ski-WAM v1 fixed chunk action model")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v0-checkpoint", type=Path, default=ROOT_DIR / "output" / "model" / "ski_wam_v0.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "v1" / "model")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--vq-epochs", type=int, default=80)
    parser.add_argument("--dynamics-epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--diversity-weight", type=float, default=0.08)
    parser.add_argument("--continuity-weight", type=float, default=0.02)
    parser.add_argument("--switch-weight", type=float, default=0.01)
    parser.add_argument("--velocity-weight", type=float, default=0.25)
    parser.add_argument("--action-weight", type=float, default=0.25)
    parser.add_argument("--smoothness-weight", type=float, default=0.02)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
