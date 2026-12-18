"""Evaluate action utility across 0.5--2.0 second prediction horizons."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

V22_DIR = Path(__file__).resolve().parent
V21_DIR = V22_DIR.parent / "v2_1"
V2_DIR = V22_DIR.parent / "v2"
V1_DIR = V22_DIR.parent / "v1"
ROOT_DIR = V22_DIR.parent
sys.path[:0] = [str(V22_DIR), str(V21_DIR), str(V2_DIR), str(V1_DIR), str(ROOT_DIR)]

from dataset import constant_velocity, load_sequences
from evaluate_v0 import compute_metrics
from evaluate_v1 import load_models
from models_v1 import ChunkActionConditionedDynamics
from models_v2 import PastOnlyDynamics
from rollout import (
    HORIZONS,
    action_gain,
    autoregressive_best_of_topk_rollout,
    autoregressive_oracle_rollout,
    autoregressive_past_only_rollout,
    autoregressive_prior_rollout,
    autoregressive_topk_mixture_rollout,
    autoregressive_uncertainty_gated_rollout,
    deterministic_percentile_cases,
    extract_oracle_tokens,
)

ROBUST_CHANNELS = np.r_[0:34, 51:85, 119:131]
GATE_PROFILES = {
    "loose_sensitivity_only": {"max_normalized_entropy": 0.90, "min_top1_probability": 0.15, "min_top1_top2_margin": 0.02},
    "registered": {"max_normalized_entropy": 0.85, "min_top1_probability": 0.20, "min_top1_top2_margin": 0.05},
    "strict_sensitivity_only": {"max_normalized_entropy": 0.75, "min_top1_probability": 0.25, "min_top1_top2_margin": 0.08},
}


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def _load_past(path: Path, device: torch.device) -> tuple[dict[str, Any], PastOnlyDynamics]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False); model = PastOnlyDynamics(int(checkpoint["state_dim"]), 96, 16)
    model.load_state_dict(checkpoint["model"]); model.to(device).eval(); return checkpoint, model


def _load_posterior(path: Path, device: torch.device) -> tuple[dict[str, Any], ChunkActionConditionedDynamics]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False); model = ChunkActionConditionedDynamics(int(checkpoint["state_dim"]), 96, 16, 16)
    model.load_state_dict(checkpoint["dynamics"]); model.to(device).eval(); return checkpoint, model


def _robust_reference(sequences: dict[str, Any], videos: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    train = np.concatenate([sequences[video].state for video in videos]); selected = train[:, ROBUST_CHANNELS]
    median = np.median(selected, axis=0); scale = np.maximum(1.4826 * np.median(np.abs(selected - median), axis=0), 1e-3); return median, scale


def _motion_magnitude(past_last: np.ndarray, future: np.ndarray) -> np.ndarray:
    pose = np.concatenate((past_last[:, None, :34], future[:, :, :34]), axis=1).reshape(len(future), future.shape[1] + 1, 17, 2)
    return np.linalg.norm(np.diff(pose, axis=1), axis=-1).sum(axis=1).mean(axis=1)


def _stability(prediction: np.ndarray, target: np.ndarray, past_last: np.ndarray, median: np.ndarray, scale: np.ndarray) -> dict[str, Any]:
    robust_z = np.abs((prediction[:, :, ROBUST_CHANNELS] - median) / scale)
    predicted_motion = _motion_magnitude(past_last, prediction); target_motion = _motion_magnitude(past_last, target)
    predicted_root = prediction[:, :, 128:130].sum(axis=1) / 30.0; target_root = target[:, :, 128:130].sum(axis=1) / 30.0
    final_pose = prediction[:, -1, :34].reshape(-1, 17, 2); target_pose = target[:, -1, :34].reshape(-1, 17, 2)
    result = {
        "finite": bool(np.isfinite(prediction).all()), "max_robust_z": float(np.max(robust_z)),
        "windows_with_any_value_over_4_robust_sd_fraction": float(np.mean(np.any(robust_z > 4, axis=(1, 2)))),
        "motion_magnitude_ratio_mean": float(np.mean(predicted_motion / np.maximum(target_motion, 1e-8))),
        "static_freeze_fraction": float(np.mean(predicted_motion < 0.1 * target_motion)),
        "integrated_root_trajectory_error_mean": float(np.linalg.norm(predicted_root - target_root, axis=1).mean()),
        "final_frame_pose_error_mean": float(np.linalg.norm(final_pose - target_pose, axis=-1).mean()),
    }
    result["severe_abnormality"] = bool(not result["finite"] or result["max_robust_z"] > 10 or result["static_freeze_fraction"] >= 0.25)
    return result


def _growth_summary(gains: dict[str, Any]) -> dict[str, Any]:
    long_keys = ("30", "45", "60"); long_success = sum(gains[key]["better_metric_count"] >= 3 for key in long_keys)
    geometric_peak = max(max(gains[key]["relative_gain_percent"]["normalized_pose_error"], gains[key]["relative_gain_percent"]["joint_angle_mae_deg"]) for key in long_keys)
    fields = ("normalized_pose_error", "joint_angle_mae_deg", "future_trajectory_correlation")
    growth = {}
    for field in fields:
        short = gains["15"]["relative_gain_percent"][field]
        long_mean = float(np.mean([gains[key]["relative_gain_percent"][field] for key in long_keys]))
        values = np.asarray([gains[str(horizon)]["relative_gain_percent"][field] for horizon in HORIZONS])
        growth[field] = {"short_gain_percent": short, "long_horizon_mean_gain_percent": long_mean, "long_minus_short_percentage_points": long_mean - short, "linear_slope_per_second": float(np.polyfit(np.asarray(HORIZONS) / 30.0, values, 1)[0]), "overall_increase": bool(long_mean > short)}
    supported = long_success >= 2 and geometric_peak > 5.0
    partial = not supported and any(gains[key]["better_metric_count"] >= 2 for key in long_keys) and any(item["overall_increase"] for item in growth.values())
    classification = "SUPPORTED" if supported else ("PARTLY_SUPPORTED" if partial else "NOT_SUPPORTED")
    return {"long_horizons_with_at_least_3_of_4_better": int(long_success), "max_long_horizon_pose_or_angle_relative_gain_percent": float(geometric_peak), "gain_growth": growth, "classification": classification}


def evaluate(args: argparse.Namespace) -> None:
    process_start = time.perf_counter(); device = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device))
    v1_checkpoint, v1_models = load_models(args.v1_checkpoint, device); past_checkpoint, past_model = _load_past(args.past_checkpoint, device); posterior_checkpoint, posterior_model = _load_posterior(args.posterior_checkpoint, device)
    mean, std = v1_checkpoint["mean"].numpy(), v1_checkpoint["std"].numpy(); np.testing.assert_allclose(mean, past_checkpoint["mean"].numpy(), rtol=0, atol=0); np.testing.assert_allclose(mean, posterior_checkpoint["mean"].numpy(), rtol=0, atol=0)
    sequences = load_sequences(args.dataset); sequence = sequences["test5"]
    starts = np.arange(0, len(sequence.state) - 30 - 60 + 1, 3, dtype=np.int64)
    trajectory_raw = np.stack([sequence.state[start:start + 90] for start in starts]); trajectory = torch.from_numpy(((trajectory_raw - mean) / std).astype(np.float32)).to(device)
    past = trajectory[:, :30]; target = trajectory_raw[:, 30:90]; past_raw = trajectory_raw[:, :30]

    rollout_start = time.perf_counter(); oracle_tokens = extract_oracle_tokens(trajectory, v1_models["encoder"], v1_models["quantizer"], 4)
    controls = json.loads(args.v2_1_controls.read_text()); mapping = torch.as_tensor([controls["wrong_token_mapping"][str(index)] for index in range(16)], dtype=torch.long, device=device); wrong_tokens = mapping[oracle_tokens]
    with torch.no_grad():
        past_rollout = autoregressive_past_only_rollout(past, past_model, 4)
        prior_rollout, prior_tokens = autoregressive_prior_rollout(past, v1_models["predictor"], posterior_model, 4)
        mixture_rollout, mixture_sequences, mixture_weights, mixture_uncertainty = autoregressive_topk_mixture_rollout(past, v1_models["predictor"], posterior_model, 4, 3)
        best_top3_rollout, best_top3_rank = autoregressive_best_of_topk_rollout(past, trajectory[:, 30:90], v1_models["predictor"], posterior_model, 4, 3)
        gated_outputs = {name: autoregressive_uncertainty_gated_rollout(past, v1_models["predictor"], posterior_model, past_model, thresholds, 4) for name, thresholds in GATE_PROFILES.items()}
        posterior_rollout = autoregressive_oracle_rollout(past, oracle_tokens, posterior_model)
        wrong_rollout = autoregressive_oracle_rollout(past, wrong_tokens, posterior_model)
    routes = {
        "constant_velocity": np.stack([constant_velocity(item, 60) for item in past_raw]),
        "past_only": past_rollout.cpu().numpy() * std + mean,
        "prior_top1": prior_rollout.cpu().numpy() * std + mean,
        "prior_top3_mixture": mixture_rollout.cpu().numpy() * std + mean,
        "uncertainty_gated": gated_outputs["registered"][0].cpu().numpy() * std + mean,
        "posterior_action": posterior_rollout.cpu().numpy() * std + mean,
        "best_of_top3_analysis_upper_bound": best_top3_rollout.cpu().numpy() * std + mean,
        "wrong_action": wrong_rollout.cpu().numpy() * std + mean,
    }
    sensitivity_routes = {name: output[0].cpu().numpy() * std + mean for name, output in gated_outputs.items() if name != "registered"}
    rollout_s = time.perf_counter() - rollout_start

    evaluation_start = time.perf_counter(); metrics_by_horizon, gains, prior_gaps, mixture_gaps, gated_gaps, prior_vs_past, mixture_vs_top1, gated_vs_top1, gated_vs_mixture, gated_vs_past = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    gate_sensitivity = {name: {"thresholds": GATE_PROFILES[name], "overall_action_use_fraction": float(output[1].float().mean().cpu()), "action_use_fraction_by_block": [float(value) for value in output[1].float().mean(dim=0).cpu().tolist()]} for name, output in gated_outputs.items()}
    for frames in HORIZONS:
        key = str(frames); quality = np.stack([sequence.quality_mask[start + 30:start + 30 + frames] for start in starts])
        metrics = {name: compute_metrics(value[:, :frames], target[:, :frames], quality) for name, value in routes.items()}
        sensitivity_metrics = {name: compute_metrics(value[:, :frames], target[:, :frames], quality) for name, value in sensitivity_routes.items()}
        metrics_by_horizon[key] = {"seconds": frames / 30.0, "metrics": metrics}
        gains[key] = {"seconds": frames / 30.0, **action_gain(metrics["past_only"], metrics["posterior_action"])}
        prior_gaps[key] = {"seconds": frames / 30.0, **action_gain(metrics["prior_top1"], metrics["posterior_action"])}
        mixture_gaps[key] = {"seconds": frames / 30.0, **action_gain(metrics["prior_top3_mixture"], metrics["posterior_action"])}
        gated_gaps[key] = {"seconds": frames / 30.0, **action_gain(metrics["uncertainty_gated"], metrics["posterior_action"])}
        prior_vs_past[key] = {"seconds": frames / 30.0, **action_gain(metrics["past_only"], metrics["prior_top1"])}
        mixture_vs_top1[key] = {"seconds": frames / 30.0, **action_gain(metrics["prior_top1"], metrics["prior_top3_mixture"])}
        gated_vs_top1[key] = {"seconds": frames / 30.0, **action_gain(metrics["prior_top1"], metrics["uncertainty_gated"])}
        gated_vs_mixture[key] = {"seconds": frames / 30.0, **action_gain(metrics["prior_top3_mixture"], metrics["uncertainty_gated"])}
        gated_vs_past[key] = {"seconds": frames / 30.0, **action_gain(metrics["past_only"], metrics["uncertainty_gated"])}
        for name in sensitivity_routes: gate_sensitivity[name].setdefault("metrics_by_horizon", {})[key] = sensitivity_metrics[name]
    growth = _growth_summary(gains); median, scale = _robust_reference(sequences, tuple(v1_checkpoint["train_videos"]))
    drift = {name: _stability(value, target, past_raw[:, -1], median, scale) for name, value in routes.items()}
    pose_speed = np.linalg.norm(past_raw[:, :, 51:85].reshape(len(past_raw), 30, 17, 2), axis=-1).mean(axis=(1, 2)); selected_cases = deterministic_percentile_cases(pose_speed, starts)
    evaluation_s = time.perf_counter() - evaluation_start

    oracle_advantage_long = sum(gated_gaps[key]["better_metric_count"] >= 3 for key in ("30", "45", "60"))
    prior_utility_long = sum(prior_vs_past[key]["better_metric_count"] >= 3 for key in ("30", "45", "60"))
    if growth["classification"] == "SUPPORTED" and oracle_advantage_long >= 2 and prior_utility_long < 2: prior_bottleneck = "YES"
    elif growth["classification"] != "NOT_SUPPORTED" and oracle_advantage_long >= 1: prior_bottleneck = "PARTLY"
    else: prior_bottleneck = "NO"
    action_useful = "YES" if growth["classification"] == "SUPPORTED" else ("PARTLY" if growth["classification"] == "PARTLY_SUPPORTED" else "NO")
    representation_useful = action_useful
    keep_representation = "YES" if growth["classification"] == "SUPPORTED" else ("PARTLY" if growth["classification"] == "PARTLY_SUPPORTED" else "NO")
    mixture_long_wins = sum(mixture_vs_top1[key]["better_metric_count"] >= 3 for key in ("30", "45", "60"))
    mixture_any_wins = sum(mixture_vs_top1[key]["better_metric_count"] >= 2 for key in ("15", "30", "45", "60"))
    top3_mixture_better = "YES" if mixture_long_wins >= 2 else ("PARTLY" if mixture_any_wins >= 2 else "NO")
    gate_long_wins = sum(gated_vs_top1[key]["better_metric_count"] >= 3 or gated_vs_mixture[key]["better_metric_count"] >= 3 for key in ("30", "45", "60"))
    gate_any_wins = sum(gated_vs_top1[key]["better_metric_count"] >= 2 or gated_vs_mixture[key]["better_metric_count"] >= 2 for key in ("15", "30", "45", "60"))
    gate_reduces_degradation = "YES" if gate_long_wins >= 2 else ("PARTLY" if gate_any_wins >= 2 else "NO")
    safe_long = sum(gated_vs_past[key]["better_metric_count"] >= 3 for key in ("30", "45", "60"))
    safe_use = "YES" if safe_long >= 2 and gate_sensitivity["registered"]["overall_action_use_fraction"] > 0 else ("PARTLY" if gate_sensitivity["registered"]["overall_action_use_fraction"] > 0 and any(gated_vs_past[key]["better_metric_count"] >= 2 for key in ("15", "30", "45", "60")) else "NO")
    exact_required = "NO" if top3_mixture_better in {"YES", "PARTLY"} and safe_use in {"YES", "PARTLY"} else ("PARTLY" if safe_use in {"YES", "PARTLY"} else "YES")
    final_status = {"SUPPORTED": "PASS", "PARTLY_SUPPORTED": "PARTIAL", "NOT_SUPPORTED": "FAIL"}[growth["classification"]]
    leakage = {
        "oracle_token_extraction": "frozen v1 q(A|real 30-frame block context, corresponding real 15-frame block future)",
        "dynamics_inputs": ["predicted/current 30-frame state context", "three discrete token IDs"],
        "raw_or_continuous_future_to_dynamics": False, "prior_rollout_future_access": False,
        "codebook_size": 16, "action_chunk": 6, "chunk_layout": [6, 6, 3],
    }
    summary = {
        "schema": "Ski-WAM-v2.2-evaluation", "device": str(device), "validation_video": "test5", "full_validation_windows_at_0.5s": 118, "consistent_2s_eligible_windows": int(len(starts)),
        "context_frames": 30, "horizons_frames": list(HORIZONS), "small_data_prototype_evidence": True, "overfit_risk": {"v2_1_best_validation_epoch": int(posterior_checkpoint["best_epoch"]), "classification": "OVERFIT_RISK"},
        "long_horizon_action_utility": growth["classification"], "action_becomes_more_useful": action_useful,
        "representation_useful_when_correct_action_known": representation_useful, "action_prior_main_bottleneck": prior_bottleneck,
        "keep_current_action_representation": keep_representation, "final_status": final_status,
        "top3_mixture_better_than_top1": top3_mixture_better, "uncertainty_gate_reduces_wrong_action_degradation": gate_reduces_degradation,
        "safe_latent_action_use_with_imperfect_prior": safe_use, "action_prior_exact_classification_required": exact_required,
        "selected_cases": selected_cases, "leakage_control": leakage,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "action_gain_vs_horizon.json").write_text(json.dumps({"metrics_by_horizon": metrics_by_horizon, "posterior_vs_past_only": gains, "oracle_posterior_vs_prior_top1": prior_gaps, "oracle_posterior_vs_top3_mixture": mixture_gaps, "oracle_posterior_vs_uncertainty_gated": gated_gaps, "prior_top1_vs_past_only": prior_vs_past, "top3_mixture_vs_top1": mixture_vs_top1, "uncertainty_gated_vs_top1": gated_vs_top1, "uncertainty_gated_vs_mixture": gated_vs_mixture, "uncertainty_gated_vs_past_only": gated_vs_past, "growth_summary": growth}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "uncertainty_aware_prior_analysis.json").write_text(json.dumps({"registered_gate": {"thresholds": GATE_PROFILES["registered"], "selection_rule": "all three conditions must pass; fixed before v2.2 evaluation"}, "gate_sensitivity": gate_sensitivity, "top3_definition": "top three complete 3-slot sequences under factorized joint Prior probability; weights renormalized across selected sequences", "best_of_top3_definition": "per-block Ground Truth pose error selects one candidate; analysis upper bound only, not deployable", "conclusions": {"top3_mixture_better_than_top1": top3_mixture_better, "gate_reduces_degradation": gate_reduces_degradation, "safe_use_with_imperfect_prior": safe_use, "action_prior_exact_classification_required": exact_required}}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "drift_analysis.json").write_text(json.dumps(drift, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "evaluation_summary_v2_2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output_dir / "long_horizon_rollouts.npz", starts=starts, past=past_raw, gt=target, oracle_tokens=oracle_tokens.cpu().numpy(), wrong_tokens=wrong_tokens.cpu().numpy(), prior_tokens=prior_tokens.cpu().numpy(), top3_sequences=mixture_sequences.cpu().numpy(), top3_weights=mixture_weights.cpu().numpy(), top3_best_rank=best_top3_rank.cpu().numpy(), registered_gate_decision=gated_outputs["registered"][1].cpu().numpy(), prior_normalized_entropy=mixture_uncertainty["normalized_entropy"].cpu().numpy(), prior_top1_probability=mixture_uncertainty["top1_probability"].cpu().numpy(), prior_top1_top2_margin=mixture_uncertainty["top1_top2_margin"].cpu().numpy(), **routes)
    runtime = {"evaluation_s": evaluation_s, "rollout_s": rollout_s, "evaluation_process_total_s": time.perf_counter() - process_start, "peak_process_memory_mb": _peak_rss_mb(), "device": str(device)}
    (args.output_dir / "runtime_evaluation_v2_2.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "growth": growth, "gains": gains, "prior_gaps": prior_gaps, "drift": drift, "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ski-WAM v2.2 horizon utility")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v1-checkpoint", type=Path, default=ROOT_DIR / "output" / "v1" / "model" / "ski_wam_v1.pt")
    parser.add_argument("--past-checkpoint", type=Path, default=ROOT_DIR / "output" / "v2" / "model" / "past_only_dynamics.pt")
    parser.add_argument("--posterior-checkpoint", type=Path, default=ROOT_DIR / "output" / "v2_1" / "model" / "posterior_conditioned_dynamics.pt")
    parser.add_argument("--v2-1-controls", type=Path, default=ROOT_DIR / "output" / "v2_1" / "evaluation" / "action_information_controls.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "v2_2" / "evaluation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps")); return parser.parse_args()


if __name__ == "__main__": evaluate(parse_args())
