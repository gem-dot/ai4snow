#!/usr/bin/env python3
"""Run the frozen Stage3A -> Stage5 Round1/Round2 -> Avatar path for H0-H3."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
EXP = ROOT / "worker" / "ai4snow" / "experiments" / "ambiguity_search"
AI4SNOW = ROOT / "worker" / "ai4snow"
STAGE3 = AI4SNOW / "stage3A" / "run_stage3a.py"
STAGE5_R1 = AI4SNOW / "ski_motion" / "run_ski_motion.py"
STAGE5_R2 = AI4SNOW / "ski_motion" / "run_natural_motion.py"
AVATAR_PYTHON = Path(sys.executable)

CASES = {
    "test2": {
        "video": AI4SNOW / "input" / "test2.MP4",
        "foundation": AI4SNOW / "stage2A" / "output" / "test2" / "foundation" / "pose_sequence.pt",
        "baseline_motion": AI4SNOW / "output" / "avatar_preview_validation" / "test2" / "stage5_round2" / "optimized_avatar_motion.npz",
        "baseline_report": AI4SNOW / "output" / "avatar_preview_validation" / "test2" / "stage5_round2" / "solver_metrics_round2.json",
    },
    "test3": {
        "video": AI4SNOW / "input" / "test3.mov",
        "foundation": AI4SNOW / "stage2A" / "output" / "test3" / "foundation" / "pose_sequence.pt",
        "baseline_motion": AI4SNOW / "ski_motion" / "output" / "generalization" / "case_B" / "round2" / "optimized_avatar_motion.npz",
        "baseline_report": AI4SNOW / "ski_motion" / "output" / "generalization" / "case_B" / "round2" / "solver_metrics_round2.json",
    },
    "test5": {
        "video": AI4SNOW / "input" / "test5.mov",
        "foundation": AI4SNOW / "stage2A" / "output" / "test5" / "foundation" / "pose_sequence.pt",
        "baseline_motion": AI4SNOW / "ski_motion" / "output" / "generalization" / "case_C" / "round2" / "optimized_avatar_motion.npz",
        "baseline_report": AI4SNOW / "ski_motion" / "output" / "generalization" / "case_C" / "round2" / "solver_metrics_round2.json",
    },
}
HYPOTHESES = ("H0", "H1", "H2", "H3")


def run(command: list[str], log_path: Path, cwd: Path = AI4SNOW) -> float:
    started = time.perf_counter()
    completed = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text((completed.stdout or "") + "\n--- STDERR ---\n" + (completed.stderr or ""), encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}; see {log_path}")
    return time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=tuple(CASES), action="append")
    parser.add_argument("--hypothesis", choices=HYPOTHESES, action="append")
    parser.add_argument("--skip-avatar", action="store_true")
    args = parser.parse_args()
    cases = args.case or list(CASES)
    hypotheses = args.hypothesis or list(HYPOTHESES)
    summary = {"schema": "AI4SnowAmbiguitySearch-Run-v1", "cases": {}, "parameters": {"stage5_round1_iterations": 450, "stage5_round1_learning_rate": 0.02, "stage5_round1_device": "cpu", "stage5_round2_stage_a_iterations": 180, "stage5_round2_stage_b_iterations": 320, "stage5_round2_device": "cpu", "avatar_resolution": 320, "avatar_fps": "Foundation fps", "hypotheses": hypotheses}}

    for case in cases:
        cfg = CASES[case]
        with np.load(cfg["baseline_motion"], allow_pickle=False) as baseline:
            source_timestamps = np.asarray(baseline["source_timestamps"], dtype=np.float64)
        start_sec = float(source_timestamps[0])
        duration_sec = float(source_timestamps[-1] - source_timestamps[0])
        case_summary = {"segment": {"start_sec": start_sec, "end_sec": float(source_timestamps[-1]), "frames": int(len(source_timestamps))}, "hypotheses": {}}
        for hypothesis in hypotheses:
            hdir = EXP / case / hypothesis
            pose_path = hdir / "pose3d" / "pose3d_hypothesis.npz"
            if not pose_path.is_file():
                raise FileNotFoundError(pose_path)
            stage3_root = hdir / "stage3A"
            r1_dir = hdir / "stage5" / "round1"
            r2_dir = hdir / "stage5" / "round2"
            hdir.mkdir(parents=True, exist_ok=True)
            runtime = {}
            runtime["stage3_seconds"] = run([
                "conda", "run", "-n", "snowboard", "python", str(STAGE3),
                "--pose3d", str(pose_path), "--output-root", str(stage3_root),
            ], hdir / "stage3A.log")
            stage3_dir = stage3_root / "pose3d_hypothesis"
            clean = stage3_dir / "motion_clean.npz"
            avatar = stage3_dir / "avatar_motion.npz"
            if not clean.is_file() or not avatar.is_file():
                raise FileNotFoundError(f"Stage3A outputs missing for {case}/{hypothesis}: {stage3_dir}")
            runtime["stage5_round1_seconds"] = run([
                "conda", "run", "-n", "snowboard", "python", str(STAGE5_R1),
                "--foundation", str(cfg["foundation"]), "--motion-clean", str(clean), "--avatar-motion", str(avatar),
                "--video", str(cfg["video"]), "--start-sec", f"{start_sec:.12f}", "--duration-sec", f"{duration_sec:.12f}",
                "--iterations", "450", "--learning-rate", "0.02", "--device", "cpu", "--output-dir", str(r1_dir),
            ], hdir / "stage5_round1.log")
            r1_clean = r1_dir / "optimized_clean_motion.npz"
            r1_avatar = r1_dir / "optimized_avatar_motion.npz"
            r1_metrics = r1_dir / "solver_metrics.json"
            runtime["stage5_round2_seconds"] = run([
                "conda", "run", "-n", "snowboard", "python", str(STAGE5_R2),
                "--foundation", str(cfg["foundation"]), "--stage3-clean", str(clean), "--stage3-avatar", str(avatar),
                "--round1-clean", str(r1_clean), "--round1-avatar", str(r1_avatar), "--round1-metrics", str(r1_metrics),
                "--video", str(cfg["video"]), "--stage-a-iterations", "180", "--stage-b-iterations", "320", "--device", "cpu",
                "--avatar-python", str(AVATAR_PYTHON), "--output-dir", str(r2_dir),
            ], hdir / "stage5_round2.log")
            preview = r2_dir / "avatar_preview_round2.mp4"
            if not args.skip_avatar and not preview.is_file():
                raise FileNotFoundError(preview)
            # User-facing per-hypothesis convenience artifacts, while keeping
            # the full frozen Stage5 directories intact for auditability.
            if preview.is_file():
                shutil.copy2(preview, hdir / "avatar_preview.mp4")
            shutil.copy2(r2_dir / "optimized_avatar_motion.npz", hdir / "avatar_motion.npz")
            shutil.copy2(r2_dir / "solver_metrics_round2.json", hdir / "metrics.json")
            metadata = {
                "case": case, "hypothesis": hypothesis, "input_pose3d": str(pose_path.resolve()),
                "stage3_dir": str(stage3_dir.resolve()), "stage5_round1_dir": str(r1_dir.resolve()), "stage5_round2_dir": str(r2_dir.resolve()),
                "avatar_preview": str((hdir / "avatar_preview.mp4").resolve()), "avatar_motion": str((hdir / "avatar_motion.npz").resolve()),
                "metrics": str((hdir / "metrics.json").resolve()), "runtime_seconds": runtime,
                "stage5_round2_status": json.loads((r2_dir / "solver_metrics_round2.json").read_text(encoding="utf-8"))["conclusion"]["status"],
            }
            (hdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            case_summary["hypotheses"][hypothesis] = metadata
            print(json.dumps(metadata, ensure_ascii=False), flush=True)
        summary["cases"][case] = case_summary
    (EXP / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
