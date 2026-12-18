"""统一评估 CV / Ski-WAM v0 / Ski-WAM v1 与 chunk-token persistence。"""

from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

V1_DIR = Path(__file__).resolve().parent
ROOT_DIR = V1_DIR.parent
sys.path[:0] = [str(V1_DIR), str(ROOT_DIR)]

from chunk_action import ACTION_CHUNK, NUM_ACTION_CHUNKS, switches_per_second, token_run_lengths
from dataset import SkiWindowDataset, constant_velocity, load_sequences
from evaluate_v0 import compute_metrics
from latent_action import VectorQuantizer
from models_v1 import ChunkActionConditionedDynamics, ChunkActionPredictor, ChunkTransitionDecoder, ChunkTransitionEncoder, quantize_chunks


CODEBOOK_SIZE = 16
SEMANTIC_FIELDS = (
    "delta_left_knee_angle", "delta_right_knee_angle", "delta_torso_lean",
    "mean_root_velocity_x", "mean_root_velocity_y", "mean_pose_velocity",
    "mean_body_scale_trend",
)
SIGNATURE_FIELDS = (
    "left_knee_delta", "right_knee_delta", "torso_lean_delta",
    "root_vx_delta", "root_vy_delta", "scale_change_delta",
)


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def load_models(path: Path, device: torch.device) -> tuple[dict[str, Any], dict[str, torch.nn.Module]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dim = int(checkpoint["state_dim"]); latent = int(checkpoint["latent_dim"]); codebook = int(checkpoint["codebook_size"])
    models: dict[str, torch.nn.Module] = {
        "encoder": ChunkTransitionEncoder(state_dim, 64, latent),
        "quantizer": VectorQuantizer(codebook, latent),
        "transition_decoder": ChunkTransitionDecoder(64, latent, state_dim),
        "predictor": ChunkActionPredictor(state_dim, 64, codebook),
        "dynamics": ChunkActionConditionedDynamics(state_dim, 96, codebook, latent),
    }
    for name, model in models.items():
        model.load_state_dict(checkpoint[name]); model.to(device).eval()
    return checkpoint, models


@torch.no_grad()
def infer_dataset(data: SkiWindowDataset, models: dict[str, torch.nn.Module], mean: np.ndarray, std: np.ndarray, device: torch.device) -> dict[str, np.ndarray]:
    loader = DataLoader(data, batch_size=64, shuffle=False)
    result: dict[str, list[np.ndarray]] = {key: [] for key in ("wam_v1", "gt", "constant_velocity", "predicted_tokens", "oracle_tokens", "start")}
    for batch in loader:
        past = batch["past"].to(device); future = batch["future"].to(device)
        predicted_tokens = models["predictor"](past).argmax(dim=-1)
        prediction = models["dynamics"](past, predicted_tokens)
        latent, _, _ = models["encoder"](past, future)
        oracle_tokens = quantize_chunks(models["quantizer"], latent)["indices"]
        past_raw = past.cpu().numpy() * std + mean
        result["wam_v1"].append(prediction.cpu().numpy() * std + mean)
        result["gt"].append(future.cpu().numpy() * std + mean)
        result["constant_velocity"].append(np.stack([constant_velocity(item, data.future) for item in past_raw]))
        result["predicted_tokens"].append(predicted_tokens.cpu().numpy())
        result["oracle_tokens"].append(oracle_tokens.cpu().numpy())
        result["start"].append(batch["start"].numpy())
    return {key: np.concatenate(value) for key, value in result.items()}


def _summarize_runs(runs: list[int]) -> dict[str, dict[str, float]]:
    values = np.asarray(runs, dtype=np.float64)
    def one(scale: float) -> dict[str, float]:
        scaled = values * scale
        return {name: float(value) for name, value in zip(("mean", "median", "p25", "p75", "p95"), (np.mean(scaled), np.median(scaled), np.percentile(scaled, 25), np.percentile(scaled, 75), np.percentile(scaled, 95)))}
    return {"frames": one(1.0), "seconds": one(1.0 / 30.0)}


def v0_temporal_stats(v0_evaluation_dir: Path) -> dict[str, Any]:
    runs: list[int] = []; switches = 0; frame_count = 0
    for path in sorted((v0_evaluation_dir / "timelines").glob("*/timeline_data.npz")):
        tokens = np.load(path)["oracle_token"].astype(np.int64)
        item = token_run_lengths(tokens)
        runs.extend(item["runs"]); switches += int(np.sum(tokens[1:] != tokens[:-1])); frame_count += len(tokens)
    return {"duration": _summarize_runs(runs), "switches_per_second": float(switches / (frame_count / 30.0)), "run_count": len(runs)}


def _semantic_vector(chunk: np.ndarray) -> np.ndarray:
    pose_velocity = chunk[:, 51:85].reshape(len(chunk), 17, 2)
    return np.asarray([
        chunk[-1, 119] - chunk[0, 119], chunk[-1, 120] - chunk[0, 120], chunk[-1, 123] - chunk[0, 123],
        np.mean(chunk[:, 128]), np.mean(chunk[:, 129]), np.mean(np.linalg.norm(pose_velocity, axis=-1)), np.mean(chunk[:, 130]),
    ], dtype=np.float64)


@torch.no_grad()
def analyze_tokens(
    sequences: dict[str, Any], models: dict[str, torch.nn.Module], mean: np.ndarray, std: np.ndarray,
    device: torch.device, output_dir: Path,
) -> dict[str, Any]:
    all_tokens, all_signatures, all_semantics = [], [], []
    all_runs: list[int] = []; total_switches = 0; total_frames = 0
    transition_matrix = np.zeros((CODEBOOK_SIZE, CODEBOOK_SIZE), dtype=np.int64)
    boundary_switch_scores, boundary_stay_scores = [], []
    per_video = {}
    for video_id, sequence in sequences.items():
        # 固定全局 6-frame action units；每次只取 encoder 的第一个完整 chunk。
        chunk_starts = np.arange(30, len(sequence.state) - 14, ACTION_CHUNK, dtype=np.int64)
        past_array = np.stack([(sequence.state[start - 30:start] - mean) / std for start in chunk_starts]).astype(np.float32)
        future_array = np.stack([(sequence.state[start:start + 15] - mean) / std for start in chunk_starts]).astype(np.float32)
        tokens, predicted = [], []
        for begin in range(0, len(chunk_starts), 128):
            past = torch.from_numpy(past_array[begin:begin + 128]).to(device)
            future = torch.from_numpy(future_array[begin:begin + 128]).to(device)
            latent, _, _ = models["encoder"](past, future)
            tokens.append(quantize_chunks(models["quantizer"], latent)["indices"][:, 0].cpu().numpy())
            predicted.append(models["predictor"](past).argmax(dim=-1)[:, 0].cpu().numpy())
        token_array = np.concatenate(tokens).astype(np.int64); predicted_array = np.concatenate(predicted).astype(np.int64)
        frame_tokens = np.repeat(token_array, ACTION_CHUNK)
        frame_starts = np.repeat(chunk_starts, ACTION_CHUNK) + np.tile(np.arange(ACTION_CHUNK), len(chunk_starts))
        valid = frame_starts < len(sequence.state)
        frame_starts, frame_tokens = frame_starts[valid], frame_tokens[valid]
        duration = token_run_lengths(frame_tokens); all_runs.extend(duration["runs"])
        total_switches += int(np.sum(frame_tokens[1:] != frame_tokens[:-1])); total_frames += len(frame_tokens)
        for left, right in zip(token_array[:-1], token_array[1:]): transition_matrix[left, right] += 1

        signatures, semantics = [], []
        descriptor_indices = [119, 120, 123, 128, 129, 130]
        for start in chunk_starts:
            chunk = sequence.state[start:start + ACTION_CHUNK]
            reference = sequence.state[start - 1]
            signatures.append(chunk[:, descriptor_indices].mean(axis=0) - reference[descriptor_indices])
            semantics.append(_semantic_vector(chunk))
        signature_array = np.asarray(signatures); semantic_array = np.asarray(semantics)
        change = np.linalg.norm(np.diff(signature_array, axis=0), axis=1)
        switched = token_array[1:] != token_array[:-1]
        boundary_switch_scores.extend(change[switched].tolist()); boundary_stay_scores.extend(change[~switched].tolist())
        all_tokens.append(token_array); all_signatures.append(signature_array); all_semantics.append(semantic_array)
        timeline_path = output_dir / "timelines" / video_id / "timeline_data_v1.npz"
        timeline_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            timeline_path, chunk_start=chunk_starts, chunk_timestamp=sequence.timestamps[chunk_starts],
            oracle_token=token_array, predicted_token=predicted_array,
            frame_index=frame_starts, frame_timestamp=sequence.timestamps[frame_starts], frame_token=frame_tokens,
            descriptors=sequence.state[:, 119:131], state=sequence.state, quality_mask=sequence.quality_mask,
        )
        per_video[video_id] = {
            "chunks": int(len(token_array)), "usage": {str(k): int(v) for k, v in sorted(Counter(map(int, token_array)).items())},
            "predictor_accuracy_first_chunk": float(np.mean(token_array == predicted_array)),
            "duration": {key: value for key, value in duration.items() if key != "runs"},
            "switches_per_second": switches_per_second(frame_tokens),
        }

    tokens = np.concatenate(all_tokens); signatures = np.concatenate(all_signatures); semantics = np.concatenate(all_semantics)
    counts = np.bincount(tokens, minlength=CODEBOOK_SIZE); usage = counts / counts.sum()
    entropy = float(-np.sum(usage[usage > 0] * np.log(usage[usage > 0])))
    global_mean = signatures.mean(axis=0); total_ss = float(np.sum((signatures - global_mean) ** 2)); between_ss = 0.0
    semantic_probe = {}
    for token in range(CODEBOOK_SIZE):
        selected_signature = signatures[tokens == token]; selected_semantics = semantics[tokens == token]
        if len(selected_signature):
            mean_signature = selected_signature.mean(axis=0)
            between_ss += len(selected_signature) * float(np.sum((mean_signature - global_mean) ** 2))
            semantic_probe[str(token)] = {
                "sample_count": int(len(selected_semantics)),
                **{field: float(value) for field, value in zip(SEMANTIC_FIELDS, selected_semantics.mean(axis=0))},
                "associated_transition_signature": {field: float(value) for field, value in zip(SIGNATURE_FIELDS, mean_signature)},
            }
    mean_switch = float(np.mean(boundary_switch_scores)) if boundary_switch_scores else None
    mean_stay = float(np.mean(boundary_stay_scores)) if boundary_stay_scores else None
    alignment_ratio = None if mean_switch is None or mean_stay in (None, 0.0) else mean_switch / mean_stay
    analysis = {
        "action_chunk_frames": ACTION_CHUNK, "usage_count": {str(i): int(v) for i, v in enumerate(counts)},
        "usage_frequency": {str(i): float(v) for i, v in enumerate(usage)},
        "entropy_nats": entropy, "normalized_entropy": entropy / math.log(CODEBOOK_SIZE),
        "active_tokens": int(np.sum(counts > 0)), "max_token_share": float(usage.max()),
        "token_collapse_risk": bool(usage.max() > 0.50 or np.sum(counts > 0) < 6),
        "duration": _summarize_runs(all_runs), "switches_per_second": float(total_switches / (total_frames / 30.0)),
        "run_length_distribution_frames": {str(k): int(v) for k, v in sorted(Counter(all_runs).items())},
        "transition_matrix": transition_matrix.tolist(), "transition_signature_fields": list(SIGNATURE_FIELDS),
        "between_token_transition_variance_ratio": between_ss / max(total_ss, 1e-8),
        "boundary_alignment": {
            "mean_descriptor_regime_change_at_token_switch": mean_switch,
            "mean_descriptor_regime_change_at_token_stay": mean_stay,
            "switch_vs_stay_ratio": alignment_ratio,
        },
        "semantic_probe": semantic_probe, "per_video": per_video,
    }
    return analysis


def evaluate(args: argparse.Namespace) -> None:
    start_time = time.perf_counter()
    device = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device))
    checkpoint, models = load_models(args.checkpoint, device)
    mean, std = checkpoint["mean"].numpy(), checkpoint["std"].numpy()
    sequences = load_sequences(args.dataset)
    val_data = SkiWindowDataset(sequences, checkpoint["validation_videos"], mean, std, stride=args.stride)
    predictions = infer_dataset(val_data, models, mean, std, device)
    quality = np.stack([sequences[video_id].quality_mask[start + 30:start + 45] for video_id, start in val_data.index])
    v1_metrics = compute_metrics(predictions["wam_v1"], predictions["gt"], quality)
    cv_metrics = compute_metrics(predictions["constant_velocity"], predictions["gt"], quality)
    v0_predictions = np.load(args.v0_evaluation_dir / "validation_predictions.npz")
    if not np.array_equal(v0_predictions["start"], predictions["start"]):
        raise ValueError("v0/v1 validation window starts 不一致")
    v0_metrics_live = compute_metrics(v0_predictions["wam"], predictions["gt"], quality)
    v0_metrics_saved = json.loads((args.v0_evaluation_dir / "evaluation_metrics.json").read_text())["ski_wam_v0"]
    directions = {
        "normalized_pose_error": v1_metrics["normalized_pose_error"] < cv_metrics["normalized_pose_error"],
        "joint_angle_mae_deg": v1_metrics["joint_angle_mae_deg"] < cv_metrics["joint_angle_mae_deg"],
        "velocity_error_per_s": v1_metrics["velocity_error_per_s"] < cv_metrics["velocity_error_per_s"],
        "future_trajectory_correlation": v1_metrics["future_trajectory_correlation"] > cv_metrics["future_trajectory_correlation"],
    }
    v1_pose_window = np.mean(np.linalg.norm(predictions["wam_v1"][..., :34].reshape(-1, 15, 17, 2) - predictions["gt"][..., :34].reshape(-1, 15, 17, 2), axis=-1), axis=(1, 2))
    cv_pose_window = np.mean(np.linalg.norm(predictions["constant_velocity"][..., :34].reshape(-1, 15, 17, 2) - predictions["gt"][..., :34].reshape(-1, 15, 17, 2), axis=-1), axis=(1, 2))
    regression = {
        "normalized_pose_error_relative": v1_metrics["normalized_pose_error"] / v0_metrics_saved["normalized_pose_error"] - 1.0,
        "joint_angle_mae_relative": v1_metrics["joint_angle_mae_deg"] / v0_metrics_saved["joint_angle_mae_deg"] - 1.0,
    }
    regression["prediction_regression"] = bool(regression["normalized_pose_error_relative"] > 0.15 or regression["joint_angle_mae_relative"] > 0.15)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    token_analysis = analyze_tokens(sequences, models, mean, std, device, args.output_dir)
    v0_temporal = v0_temporal_stats(args.v0_evaluation_dir)
    temporal_comparison = {
        "v0": v0_temporal,
        "v1": {"duration": token_analysis["duration"], "switches_per_second": token_analysis["switches_per_second"]},
        "switch_rate_relative_reduction": 1.0 - token_analysis["switches_per_second"] / v0_temporal["switches_per_second"],
        "mean_duration_ratio": token_analysis["duration"]["seconds"]["mean"] / v0_temporal["duration"]["seconds"]["mean"],
    }
    result = {
        "schema": "Ski-WAM-v1-evaluation", "device": str(device), "validation_videos": list(checkpoint["validation_videos"]),
        "validation_windows": len(val_data), "constant_velocity": cv_metrics, "ski_wam_v0": v0_metrics_live, "ski_wam_v1": v1_metrics,
        "v1_better_than_cv_by_metric": directions, "v1_metrics_better_than_cv_count": int(sum(directions.values())),
        "v1_better_window_fraction_pose": float(np.mean(v1_pose_window < cv_pose_window)),
        "action_predictor_accuracy_all_chunks": float(np.mean(predictions["predicted_tokens"] == predictions["oracle_tokens"])),
        "prediction_regression_vs_v0": regression,
        "outperform_constant_velocity": "YES" if sum(directions.values()) >= 3 else ("PARTLY" if sum(directions.values()) == 2 else "NO"),
        "result_gate": "PREDICTION_REGRESSION" if regression["prediction_regression"] else "NO_PREDICTION_REGRESSION",
    }
    np.savez_compressed(
        args.output_dir / "validation_predictions_v1.npz", **predictions, quality_mask=quality,
        wam_v0=v0_predictions["wam"],
    )
    (args.output_dir / "evaluation_metrics_v1.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "latent_action_analysis_v1.json").write_text(json.dumps(token_analysis, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "temporal_comparison_v0_v1.json").write_text(json.dumps(temporal_comparison, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "token_semantic_probe.json").write_text(json.dumps(token_analysis["semantic_probe"], indent=2) + "\n", encoding="utf-8")
    runtime = {"evaluation_s": time.perf_counter() - start_time, "peak_process_memory_mb": _peak_rss_mb(), "device": str(device)}
    (args.output_dir / "runtime_evaluation.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"evaluation": result, "temporal": temporal_comparison, "token_summary": {key: token_analysis[key] for key in ("active_tokens", "max_token_share", "token_collapse_risk", "entropy_nats", "between_token_transition_variance_ratio", "boundary_alignment")}}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ski-WAM v1")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--checkpoint", type=Path, default=ROOT_DIR / "output" / "v1" / "model" / "ski_wam_v1.pt")
    parser.add_argument("--v0-evaluation-dir", type=Path, default=ROOT_DIR / "output" / "evaluation")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "v1" / "evaluation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps"))
    parser.add_argument("--stride", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
