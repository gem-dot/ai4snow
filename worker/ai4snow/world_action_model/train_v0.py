"""训练 Ski-WAM v0：先 VQ transition，再冻结 token 训练 dynamics。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from dataset import SkiWindowDataset, load_sequences, normalization_stats
from dynamics import ActionConditionedDynamics, ActionPredictor
from latent_action import TransitionDecoder, TransitionEncoder, VectorQuantizer


TRAIN_VIDEOS = ("test1", "test2", "test3")
VALIDATION_VIDEOS = ("test5",)
CONTEXT = 30
FUTURE = 15
CODEBOOK_SIZE = 16
LATENT_DIM = 16


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def weighted_mse(prediction: torch.Tensor, target: torch.Tensor, frame_weight: torch.Tensor) -> torch.Tensor:
    error = (prediction - target).pow(2).mean(dim=-1)
    return (error * frame_weight).sum() / frame_weight.sum().clamp_min(1e-6)


def velocity_loss(prediction: torch.Tensor, target: torch.Tensor, frame_weight: torch.Tensor) -> torch.Tensor:
    pred_velocity = prediction[:, 1:, :34] - prediction[:, :-1, :34]
    target_velocity = target[:, 1:, :34] - target[:, :-1, :34]
    weight = torch.minimum(frame_weight[:, 1:], frame_weight[:, :-1])
    return weighted_mse(pred_velocity, target_velocity, weight)


def acceleration_match_loss(prediction: torch.Tensor, target: torch.Tensor, frame_weight: torch.Tensor) -> torch.Tensor:
    pred_acc = prediction[:, 2:, :34] - 2 * prediction[:, 1:-1, :34] + prediction[:, :-2, :34]
    target_acc = target[:, 2:, :34] - 2 * target[:, 1:-1, :34] + target[:, :-2, :34]
    return weighted_mse(pred_acc, target_acc, frame_weight[:, 2:])


@torch.no_grad()
def assign_tokens(loader: DataLoader, encoder: nn.Module, quantizer: nn.Module, device: torch.device, count: int) -> torch.Tensor:
    labels = torch.empty(count, dtype=torch.long)
    encoder.eval()
    quantizer.eval()
    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        latent, _ = encoder(past, future)
        token = quantizer(latent)["indices"].cpu()
        labels[batch["dataset_index"].long()] = token
    return labels


@torch.no_grad()
def validation_loss(loader: DataLoader, predictor: nn.Module, dynamics: nn.Module, labels: torch.Tensor, device: torch.device) -> dict[str, float]:
    predictor.eval()
    dynamics.eval()
    losses, accuracies = [], []
    for batch in loader:
        past = batch["past"].to(device)
        future = batch["future"].to(device)
        quality = batch["future_quality"].to(device)
        token = labels[batch["dataset_index"].long()].to(device)
        logits = predictor(past)
        predicted_token = logits.argmax(dim=1)
        prediction = dynamics(past, predicted_token)
        losses.append(float(weighted_mse(prediction, future, quality).cpu()))
        accuracies.append(float((predicted_token == token).float().mean().cpu()))
    return {"future_state_loss": float(np.mean(losses)), "action_accuracy": float(np.mean(accuracies))}


def train(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    device = select_device(args.device)
    sequences = load_sequences(args.dataset)
    mean, std = normalization_stats(sequences, TRAIN_VIDEOS)
    train_data = SkiWindowDataset(sequences, TRAIN_VIDEOS, mean, std, stride=args.stride)
    val_data = SkiWindowDataset(sequences, VALIDATION_VIDEOS, mean, std, stride=args.stride)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    train_ordered = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)
    val_ordered = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)
    state_dim = int(mean.shape[0])

    encoder = TransitionEncoder(state_dim, hidden_dim=64, latent_dim=LATENT_DIM).to(device)
    quantizer = VectorQuantizer(CODEBOOK_SIZE, LATENT_DIM).to(device)
    transition_decoder = TransitionDecoder(64, LATENT_DIM, FUTURE, state_dim).to(device)
    vq_optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(quantizer.parameters()) + list(transition_decoder.parameters()),
        lr=args.learning_rate, weight_decay=1e-4,
    )
    history: dict[str, list[dict[str, float]]] = {"vq": [], "dynamics": []}

    for epoch in range(args.vq_epochs):
        encoder.train(); quantizer.train(); transition_decoder.train()
        epoch_values = []
        for batch in train_loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            quality = batch["future_quality"].to(device)
            latent, past_summary = encoder(past, future)
            quantized = quantizer(latent)
            reconstruction = transition_decoder(past_summary, quantized["quantized"])
            reconstruction_loss = weighted_mse(reconstruction, future, quality)
            loss = reconstruction_loss + quantized["vq_loss"] + args.diversity_weight * quantized["diversity_loss"]
            vq_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(transition_decoder.parameters()), 1.0)
            vq_optimizer.step()
            epoch_values.append((float(loss.detach().cpu()), float(reconstruction_loss.detach().cpu())))
        if epoch % 10 == 0 or epoch == args.vq_epochs - 1:
            labels_now = assign_tokens(train_ordered, encoder, quantizer, device, len(train_data))
            active = int(torch.unique(labels_now).numel())
            row = {"epoch": epoch + 1, "loss": float(np.mean([v[0] for v in epoch_values])), "reconstruction": float(np.mean([v[1] for v in epoch_values])), "active_tokens": active}
            history["vq"].append(row)
            print("VQ", json.dumps(row))

    for module in (encoder, quantizer, transition_decoder):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    train_labels = assign_tokens(train_ordered, encoder, quantizer, device, len(train_data))
    val_labels = assign_tokens(val_ordered, encoder, quantizer, device, len(val_data))
    counts = torch.bincount(train_labels, minlength=CODEBOOK_SIZE).float()
    class_weight = torch.where(counts > 0, counts.sum().sqrt() / counts.clamp_min(1).sqrt(), torch.zeros_like(counts))
    if class_weight.sum() > 0:
        class_weight = class_weight / class_weight[class_weight > 0].mean()
    class_weight = class_weight.to(device)

    predictor = ActionPredictor(state_dim, hidden_dim=64, codebook_size=CODEBOOK_SIZE).to(device)
    dynamics = ActionConditionedDynamics(state_dim, FUTURE, hidden_dim=96, codebook_size=CODEBOOK_SIZE, action_dim=LATENT_DIM).to(device)
    dynamics_optimizer = torch.optim.AdamW(
        list(predictor.parameters()) + list(dynamics.parameters()), lr=args.learning_rate, weight_decay=1e-4
    )
    best_loss = float("inf")
    best_states = None
    for epoch in range(args.dynamics_epochs):
        predictor.train(); dynamics.train()
        epoch_values = []
        for batch in train_loader:
            past = batch["past"].to(device)
            future = batch["future"].to(device)
            quality = batch["future_quality"].to(device)
            token = train_labels[batch["dataset_index"].long()].to(device)
            logits = predictor(past)
            oracle_prediction = dynamics(past, token)
            future_loss = weighted_mse(oracle_prediction, future, quality)
            vel_loss = velocity_loss(oracle_prediction, future, quality)
            smooth_loss = acceleration_match_loss(oracle_prediction, future, quality)
            action_loss = nn.functional.cross_entropy(logits, token, weight=class_weight)
            loss = future_loss + args.velocity_weight * vel_loss + args.action_weight * action_loss + args.smoothness_weight * smooth_loss
            dynamics_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(predictor.parameters()) + list(dynamics.parameters()), 1.0)
            dynamics_optimizer.step()
            epoch_values.append((float(loss.detach().cpu()), float(future_loss.detach().cpu()), float(action_loss.detach().cpu())))
        if epoch % 10 == 0 or epoch == args.dynamics_epochs - 1:
            validation = validation_loss(val_ordered, predictor, dynamics, val_labels, device)
            row = {
                "epoch": epoch + 1,
                "loss": float(np.mean([v[0] for v in epoch_values])),
                "future": float(np.mean([v[1] for v in epoch_values])),
                "action": float(np.mean([v[2] for v in epoch_values])),
                "val_future": validation["future_state_loss"],
                "val_action_accuracy": validation["action_accuracy"],
            }
            history["dynamics"].append(row)
            print("DYN", json.dumps(row))
            if row["val_future"] < best_loss:
                best_loss = row["val_future"]
                best_states = {
                    "predictor": {key: value.detach().cpu().clone() for key, value in predictor.state_dict().items()},
                    "dynamics": {key: value.detach().cpu().clone() for key, value in dynamics.state_dict().items()},
                    "epoch": epoch + 1,
                }

    if best_states is not None:
        predictor.load_state_dict(best_states["predictor"])
        dynamics.load_state_dict(best_states["dynamics"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "ski_wam_v0.pt"
    checkpoint = {
        "schema": "Ski-WAM-v0",
        "seed": args.seed,
        "device_used": str(device),
        "context_frames": CONTEXT,
        "future_frames": FUTURE,
        "codebook_size": CODEBOOK_SIZE,
        "latent_dim": LATENT_DIM,
        "state_dim": state_dim,
        "train_videos": TRAIN_VIDEOS,
        "validation_videos": VALIDATION_VIDEOS,
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "encoder": encoder.state_dict(),
        "quantizer": quantizer.state_dict(),
        "transition_decoder": transition_decoder.state_dict(),
        "predictor": predictor.state_dict(),
        "dynamics": dynamics.state_dict(),
        "best_dynamics_epoch": None if best_states is None else best_states["epoch"],
        "train_token_counts": torch.bincount(train_labels, minlength=CODEBOOK_SIZE),
        "args": vars(args),
    }
    torch.save(checkpoint, checkpoint_path)
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"saved={checkpoint_path} device={device} train_windows={len(train_data)} val_windows={len(val_data)}")
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Ski-WAM v0")
    parser.add_argument("--dataset", type=Path, default=MODULE_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR / "output" / "model")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--vq-epochs", type=int, default=80)
    parser.add_argument("--dynamics-epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=8e-4)
    parser.add_argument("--diversity-weight", type=float, default=0.08)
    parser.add_argument("--velocity-weight", type=float, default=0.25)
    parser.add_argument("--action-weight", type=float, default=0.25)
    parser.add_argument("--smoothness-weight", type=float, default=0.02)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
