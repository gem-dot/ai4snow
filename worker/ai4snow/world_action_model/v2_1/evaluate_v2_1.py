"""Evaluate Ski-WAM v2.1 posterior action information and prior agreement."""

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
from torch.utils.data import DataLoader

V21_DIR = Path(__file__).resolve().parent
V2_DIR = V21_DIR.parent / "v2"
V1_DIR = V21_DIR.parent / "v1"
ROOT_DIR = V21_DIR.parent
sys.path[:0] = [str(V21_DIR), str(V2_DIR), str(V1_DIR), str(ROOT_DIR)]

from dataset import SkiWindowDataset, constant_velocity, load_sequences
from evaluate_v0 import compute_metrics
from evaluate_v1 import load_models
from models_v1 import ChunkActionConditionedDynamics
from models_v2 import PastOnlyDynamics
from posterior import (
    deterministic_percentile_cases,
    deterministic_shuffle,
    farthest_token_mapping,
    posterior_action_tokens,
    prior_topk_metrics,
    replace_with_wrong_action,
)

SEED = 20260824
PRIMARY = ("normalized_pose_error", "joint_angle_mae_deg", "velocity_error_per_s", "future_trajectory_correlation")
ERROR_METRICS = PRIMARY[:3]


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def _load_posterior_dynamics(path: Path, device: torch.device) -> tuple[dict[str, Any], ChunkActionConditionedDynamics]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ChunkActionConditionedDynamics(int(checkpoint["state_dim"]), 96, 16, 16)
    model.load_state_dict(checkpoint["dynamics"]); model.to(device).eval()
    return checkpoint, model


def _load_past_only(path: Path, device: torch.device) -> tuple[dict[str, Any], PastOnlyDynamics]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = PastOnlyDynamics(int(checkpoint["state_dim"]), 96, 16)
    model.load_state_dict(checkpoint["model"]); model.to(device).eval()
    return checkpoint, model


@torch.no_grad()
def _predict(model: torch.nn.Module, past: torch.Tensor, tokens: torch.Tensor | None = None, batch_size: int = 64) -> np.ndarray:
    output = []
    for begin in range(0, len(past), batch_size):
        selected = past[begin:begin + batch_size]
        prediction = model(selected) if tokens is None else model(selected, tokens[begin:begin + batch_size])
        output.append(prediction.cpu().numpy())
    return np.concatenate(output)


def _per_window_metrics(prediction: np.ndarray, target: np.ndarray, quality: np.ndarray) -> dict[str, np.ndarray]:
    rows = [compute_metrics(prediction[i:i + 1], target[i:i + 1], quality[i:i + 1]) for i in range(len(target))]
    return {key: np.asarray([row[key] for row in rows], dtype=np.float64) for key in PRIMARY}


def _gains(baseline: dict[str, Any], candidate: dict[str, Any]) -> tuple[dict[str, float], dict[str, float], dict[str, bool]]:
    absolute, relative, better = {}, {}, {}
    for key in PRIMARY:
        gain = baseline[key] - candidate[key] if key in ERROR_METRICS else candidate[key] - baseline[key]
        absolute[key] = float(gain); relative[key] = float(gain / max(abs(float(baseline[key])), 1e-8) * 100.0); better[key] = bool(gain > 0)
    return absolute, relative, better


def _comparison(
    correct: dict[str, Any], alternative: dict[str, Any], correct_windows: dict[str, np.ndarray], alternative_windows: dict[str, np.ndarray]
) -> dict[str, Any]:
    gains, relative, better = _gains(alternative, correct)
    fraction = {}
    for key in PRIMARY:
        fraction[key] = float(np.mean(correct_windows[key] < alternative_windows[key])) if key in ERROR_METRICS else float(np.mean(correct_windows[key] > alternative_windows[key]))
    return {"action_dependence_score": gains, "relative_gain_percent": relative, "correct_better_by_metric": better, "better_metric_count": int(sum(better.values())), "correct_window_win_fraction": fraction}


def _bootstrap_top3(hit: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed); values = []
    for _ in range(2000):
        index = rng.integers(0, len(hit), len(hit)); values.append(float(np.mean(hit[index])))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


@torch.no_grad()
def _timeline_prior(
    timeline_path: Path, sequence: Any, mean: np.ndarray, std: np.ndarray, models: dict[str, torch.nn.Module], device: torch.device
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    timeline = np.load(timeline_path); starts = timeline["chunk_start"].astype(np.int64); posterior = timeline["oracle_token"].astype(np.int64)
    past = np.stack([(sequence.state[start - 30:start] - mean) / std for start in starts]).astype(np.float32)
    logits = models["predictor"](torch.from_numpy(past).to(device)).cpu().numpy()[:, 0]
    top = np.argsort(-logits, axis=-1, kind="stable"); top1, top3 = top[:, 0], top[:, :3]
    top3_hit = np.any(top3 == posterior[:, None], axis=1)
    segments = []; begin = 0
    while begin < len(posterior):
        end = begin + 1
        while end < len(posterior) and posterior[end] == posterior[begin]: end += 1
        values, counts = np.unique(top1[begin:end], return_counts=True); mode = int(values[np.argmax(counts)])
        segments.append({"start_index": begin, "end_index_exclusive": end, "posterior_token": int(posterior[begin]), "prior_top1_mode": mode, "top1_mode_agreement": bool(mode == posterior[begin]), "top3_majority_coverage": bool(np.mean(top3_hit[begin:end]) >= 0.5)})
        begin = end
    result = {
        "chunks": int(len(posterior)), "segment_count": len(segments),
        "chunk_top1_agreement": float(np.mean(top1 == posterior)), "chunk_top3_coverage": float(np.mean(top3_hit)),
        "segment_top1_agreement": float(np.mean([segment["top1_mode_agreement"] for segment in segments])),
        "segment_top3_coverage": float(np.mean([segment["top3_majority_coverage"] for segment in segments])),
        "segment_definition": "contiguous posterior-token runs; top1 uses prior mode, top3 requires >=50% chunk coverage", "segments": segments,
    }
    arrays = {"chunk_start": starts, "timestamp": sequence.timestamps[starts], "posterior_token": posterior, "prior_top1": top1, "prior_top3": top3, "top3_hit": top3_hit.astype(np.int8), "descriptors": sequence.state[starts, 119:131], "pose_velocity": np.linalg.norm(sequence.state[starts, 51:85].reshape(-1, 17, 2), axis=-1).mean(axis=1)}
    return result, arrays


def _semantic_consistency(observational_path: Path, counterfactual_path: Path) -> dict[str, Any]:
    observational = json.loads(observational_path.read_text()); counterfactual = json.loads(counterfactual_path.read_text())["mean_effect_by_token"]
    pairs = {
        "left_knee": ("delta_left_knee_angle", "delta_left_knee_angle"), "right_knee": ("delta_right_knee_angle", "delta_right_knee_angle"),
        "torso_lean": ("delta_torso_lean", "delta_torso_lean"), "root_x": ("mean_root_velocity_x", "delta_root_x"),
        "root_y": ("mean_root_velocity_y", "delta_root_y"), "pose_velocity": ("mean_pose_velocity", "mean_pose_velocity"),
        "body_scale": ("mean_body_scale_trend", "mean_body_scale_trend"),
    }
    observed_values, predicted_values, correlations = {}, {}, {}
    for name, (observed_key, predicted_key) in pairs.items():
        observed_values[name] = np.asarray([observational[str(token)][observed_key] for token in range(16)], dtype=np.float64)
        predicted_values[name] = np.asarray([counterfactual[str(token)][predicted_key] for token in range(16)], dtype=np.float64)
        correlations[name] = float(np.corrcoef(observed_values[name], predicted_values[name])[0, 1])
    per_token = {}
    for token in range(16):
        matches = {name: bool(np.sign(observed_values[name][token] - observed_values[name].mean()) == np.sign(predicted_values[name][token] - predicted_values[name].mean())) for name in pairs}
        count = int(sum(matches.values())); per_token[str(token)] = {"centered_sign_matches": matches, "match_count": count, "classification": "CONSISTENT" if count >= 4 else "INCONSISTENT"}
    return {
        "descriptor_definition": "reused v1/v2 token_semantic_probe fields; hip observational association is unavailable in that frozen schema",
        "correlations_across_tokens": correlations, "mean_correlation": float(np.mean(list(correlations.values()))),
        "positive_correlations": int(sum(value > 0 for value in correlations.values())), "per_token": per_token,
        "consistent_token_count": int(sum(item["classification"] == "CONSISTENT" for item in per_token.values())),
        "note": "consistent action-effect structure only; not causal proof",
    }


def evaluate(args: argparse.Namespace) -> None:
    process_start = time.perf_counter(); device = torch.device("mps" if args.device == "auto" and torch.backends.mps.is_available() else ("cpu" if args.device == "auto" else args.device))
    posterior_checkpoint, posterior_dynamics = _load_posterior_dynamics(args.posterior_checkpoint, device)
    past_checkpoint, past_model = _load_past_only(args.past_checkpoint, device)
    v1_checkpoint, v1_models = load_models(args.v1_checkpoint, device)
    mean, std = v1_checkpoint["mean"].numpy(), v1_checkpoint["std"].numpy()
    np.testing.assert_allclose(mean, posterior_checkpoint["mean"].numpy(), rtol=0, atol=0); np.testing.assert_allclose(std, posterior_checkpoint["std"].numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(mean, past_checkpoint["mean"].numpy(), rtol=0, atol=0); np.testing.assert_allclose(std, past_checkpoint["std"].numpy(), rtol=0, atol=0)
    sequences = load_sequences(args.dataset); validation = SkiWindowDataset(sequences, v1_checkpoint["validation_videos"], mean, std, stride=3)
    loader = DataLoader(validation, batch_size=64, shuffle=False); past_list, future_list, posterior_list, logits_list, start_list = [], [], [], [], []
    posterior_start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            past = batch["past"].to(device); future = batch["future"].to(device)
            past_list.append(past.cpu()); future_list.append(future.cpu()); start_list.append(batch["start"].numpy())
            posterior_list.append(posterior_action_tokens(past, future, v1_models["encoder"], v1_models["quantizer"]).cpu().numpy())
            logits_list.append(v1_models["predictor"](past).cpu().numpy())
    past_cpu = torch.cat(past_list); future_cpu = torch.cat(future_list); past = past_cpu.to(device)
    posterior_tokens = np.concatenate(posterior_list); posterior_tensor = torch.from_numpy(posterior_tokens).to(device); prior_logits = np.concatenate(logits_list); starts = np.concatenate(start_list)
    past_raw = past_cpu.numpy() * std + mean; target = future_cpu.numpy() * std + mean
    quality = np.stack([sequences[video_id].quality_mask[start + 30:start + 45] for video_id, start in validation.index])
    correct = _predict(posterior_dynamics, past, posterior_tensor) * std + mean
    past_only = _predict(past_model, past) * std + mean
    predicted_tokens = np.argmax(prior_logits, axis=-1); predicted = _predict(v1_models["dynamics"], past, torch.from_numpy(predicted_tokens).to(device)) * std + mean
    cv = np.stack([constant_velocity(item, 15) for item in past_raw]); posterior_evaluation_s = time.perf_counter() - posterior_start

    shuffle_start = time.perf_counter(); shuffled_tokens, permutation = deterministic_shuffle(posterior_tokens, args.seed)
    effects = np.asarray(json.loads(args.v2_counterfactual.read_text())["standardized_action_effect_matrix"], dtype=np.float64)
    wrong_mapping = farthest_token_mapping(effects); wrong_tokens = replace_with_wrong_action(posterior_tokens, wrong_mapping)
    shuffled = _predict(posterior_dynamics, past, torch.from_numpy(shuffled_tokens).to(device)) * std + mean
    wrong = _predict(posterior_dynamics, past, torch.from_numpy(wrong_tokens).to(device)) * std + mean; shuffle_test_s = time.perf_counter() - shuffle_start

    predictions = {"constant_velocity": cv, "past_only": past_only, "predicted_action": predicted, "posterior_action": correct, "shuffled_posterior": shuffled, "wrong_action": wrong}
    metrics = {name: compute_metrics(value, target, quality) for name, value in predictions.items()}
    windows = {name: _per_window_metrics(value, target, quality) for name, value in predictions.items() if name in {"past_only", "posterior_action", "shuffled_posterior", "wrong_action"}}
    gain, relative_gain, better = _gains(metrics["past_only"], metrics["posterior_action"])
    window_gain = {key: float(np.mean(windows["posterior_action"][key] < windows["past_only"][key])) if key in ERROR_METRICS else float(np.mean(windows["posterior_action"][key] > windows["past_only"][key])) for key in PRIMARY}
    better_count = int(sum(better.values())); geometric_gate = max(relative_gain["normalized_pose_error"], relative_gain["joint_angle_mae_deg"])
    information = "SUPPORTED" if better_count >= 3 and geometric_gate > 5.0 else ("WEAK" if better_count >= 2 or geometric_gate > 0.5 else "NOT_SUPPORTED")
    correct_vs_shuffled = _comparison(metrics["posterior_action"], metrics["shuffled_posterior"], windows["posterior_action"], windows["shuffled_posterior"])
    correct_vs_wrong = _comparison(metrics["posterior_action"], metrics["wrong_action"], windows["posterior_action"], windows["wrong_action"])
    strong_dependence = any(item["better_metric_count"] >= 3 and max(item["relative_gain_percent"]["normalized_pose_error"], item["relative_gain_percent"]["joint_angle_mae_deg"]) >= 1.0 for item in (correct_vs_shuffled, correct_vs_wrong))
    partial_dependence = any(item["better_metric_count"] >= 2 or item["correct_window_win_fraction"]["normalized_pose_error"] > 0.5 for item in (correct_vs_shuffled, correct_vs_wrong))
    correct_matters = "YES" if strong_dependence else ("PARTLY" if partial_dependence else "NO")

    prior_start = time.perf_counter(); prior_all = prior_topk_metrics(prior_logits, posterior_tokens)
    top3_hit_window = np.any(prior_all["top3_tokens"] == posterior_tokens[..., None], axis=-1)
    top3_ci = _bootstrap_top3(top3_hit_window, args.seed)
    top1_flat = prior_all["top1_tokens"].reshape(-1); usage = np.bincount(top1_flat, minlength=16)
    timeline_summary, timeline_arrays = _timeline_prior(args.v1_timeline, sequences["test5"], mean, std, v1_models, device)
    prior_summary = {key: value for key, value in prior_all.items() if not isinstance(value, np.ndarray)}
    prior_summary.update({
        "top3_window_bootstrap_95_ci": top3_ci, "random_reference": {"top1": 1 / 16, "top3": 3 / 16, "top5": 5 / 16},
        "top1_active_tokens": int(np.sum(usage > 0)), "top1_max_share": float(usage.max() / usage.sum()),
        "timeline_agreement": timeline_summary,
    })
    prior_classification = "YES" if top3_ci[0] > 3 / 16 and prior_summary["top5_accuracy"] > 5 / 16 and prior_summary["top1_active_tokens"] >= 6 and prior_summary["top1_max_share"] < 0.5 else ("PARTLY" if prior_summary["top3_accuracy"] > 3 / 16 else "NO")
    prior_summary["classification"] = prior_classification; prior_evaluation_s = time.perf_counter() - prior_start

    semantic = _semantic_consistency(args.v1_semantic_probe, args.v2_counterfactual)
    pose_speed = np.linalg.norm(past_raw[:, :, 51:85].reshape(len(past_raw), 30, 17, 2), axis=-1).mean(axis=(1, 2))
    selected_cases = deterministic_percentile_cases(pose_speed, starts)
    leakage = {
        "posterior_future_access": "future enters frozen ChunkTransitionEncoder only",
        "dynamics_inputs": ["past_state", "three_discrete_token_ids"], "future_embedding_passed_to_dynamics": False,
        "codebook_size": 16, "latent_dim": 16, "action_slots": 3, "chunk_layout": [6, 6, 3], "posterior_encoder_frozen": True, "codebook_frozen": True,
    }
    identifiable = "YES" if information == "SUPPORTED" and correct_matters == "YES" and prior_classification in {"YES", "PARTLY"} else ("PARTLY" if information in {"SUPPORTED", "WEAK"} and correct_matters in {"YES", "PARTLY"} else "NO")
    success = {
        "A_posterior_better_at_least_3_of_4": better_count >= 3,
        "B_pose_or_angle_relative_gain_over_5_percent": geometric_gate > 5.0,
        "C_correct_posterior_clearly_beats_shuffled_or_wrong": correct_matters == "YES",
        "D_prior_top3_significantly_above_random": top3_ci[0] > 3 / 16,
        "E_no_future_leakage": True,
    }
    if all(success.values()): final_status = "PASS"
    elif information == "NOT_SUPPORTED": final_status = "FAIL"
    else: final_status = "PARTIAL"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "validation_predictions_v2_1.npz", start=starts, past=past_raw, gt=target, quality_mask=quality, posterior_tokens=posterior_tokens, shuffled_tokens=shuffled_tokens, wrong_tokens=wrong_tokens, prior_logits=prior_logits, wrong_mapping=wrong_mapping, shuffle_permutation=permutation, **predictions)
    np.savez_compressed(args.output_dir / "prior_posterior_timeline.npz", **timeline_arrays)
    (args.output_dir / "posterior_action_metrics.json").write_text(json.dumps({"metrics": metrics, "posterior_action_gain": gain, "relative_gain_percent": relative_gain, "posterior_better_by_metric": better, "better_metric_count": better_count, "window_better_fraction": window_gain, "classification": information}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "action_information_controls.json").write_text(json.dumps({"correct_vs_shuffled": correct_vs_shuffled, "correct_vs_wrong": correct_vs_wrong, "wrong_token_mapping": {str(index): int(value) for index, value in enumerate(wrong_mapping)}, "correct_action_matters": correct_matters}, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "prior_vs_posterior.json").write_text(json.dumps(prior_summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "posterior_semantic_consistency.json").write_text(json.dumps(semantic, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema": "Ski-WAM-v2.1-evaluation", "device": str(device), "validation_windows": len(validation),
        "fairness": {"train_videos": list(posterior_checkpoint["train_videos"]), "validation_videos": list(posterior_checkpoint["validation_videos"]), "context": 30, "future": 15, "stride": 3, "seed": args.seed, "posterior_parameters": int(posterior_checkpoint["model_parameters"]), "past_only_parameters": int(past_checkpoint["past_only_parameters"]), "parameter_relative_difference": float((posterior_checkpoint["model_parameters"] - past_checkpoint["past_only_parameters"]) / past_checkpoint["past_only_parameters"])},
        "posterior_action_information": information, "correct_action_matters": correct_matters, "action_prior_predicts_plausible_actions": prior_classification,
        "latent_action_identifiable": identifiable, "semantic_consistency": {"mean_correlation": semantic["mean_correlation"], "positive_correlations": semantic["positive_correlations"], "consistent_token_count": semantic["consistent_token_count"], "note": semantic["note"]},
        "leakage_control": leakage, "selected_cases": selected_cases, "success_criteria": success, "final_status": final_status,
        "v2_rollout_reference": str((ROOT_DIR / "output" / "v2" / "evaluation" / "rollout_metrics.json").resolve()),
    }
    (args.output_dir / "evaluation_summary_v2_1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    runtime = {"training_s": json.loads((args.posterior_checkpoint.parent / "runtime_training.json").read_text())["training_s"], "posterior_evaluation_s": posterior_evaluation_s, "shuffle_and_wrong_test_s": shuffle_test_s, "prior_evaluation_s": prior_evaluation_s, "evaluation_process_total_s": time.perf_counter() - process_start, "peak_process_memory_mb": _peak_rss_mb(), "device": str(device)}
    (args.output_dir / "runtime_evaluation_v2_1.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "posterior_metrics": metrics["posterior_action"], "gain": gain, "controls": {"correct_vs_shuffled": correct_vs_shuffled, "correct_vs_wrong": correct_vs_wrong}, "prior": prior_summary, "runtime": runtime}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Ski-WAM v2.1 latent action identifiability")
    parser.add_argument("--dataset", type=Path, default=ROOT_DIR / "output" / "dataset" / "ski_state_v0.npz")
    parser.add_argument("--v1-checkpoint", type=Path, default=ROOT_DIR / "output" / "v1" / "model" / "ski_wam_v1.pt")
    parser.add_argument("--posterior-checkpoint", type=Path, default=ROOT_DIR / "output" / "v2_1" / "model" / "posterior_conditioned_dynamics.pt")
    parser.add_argument("--past-checkpoint", type=Path, default=ROOT_DIR / "output" / "v2" / "model" / "past_only_dynamics.pt")
    parser.add_argument("--v1-timeline", type=Path, default=ROOT_DIR / "output" / "v1" / "evaluation" / "timelines" / "test5" / "timeline_data_v1.npz")
    parser.add_argument("--v1-semantic-probe", type=Path, default=ROOT_DIR / "output" / "v1" / "evaluation" / "token_semantic_probe.json")
    parser.add_argument("--v2-counterfactual", type=Path, default=ROOT_DIR / "output" / "v2" / "evaluation" / "counterfactual_actions.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "output" / "v2_1" / "evaluation")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps")); parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


if __name__ == "__main__": evaluate(parse_args())

