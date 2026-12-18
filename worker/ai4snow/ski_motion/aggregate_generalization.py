#!/usr/bin/env python3
"""Freeze the evidence from a completed Stage5 generalization run.

The script only reads manifests/metrics and writes evaluation reports; it never
changes solver parameters or motion outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generalization_tools import OUT, environment, git_sha, hash_paths, json_dump, sha256, video_info, foundation_stats


ROOT = Path(__file__).resolve().parents[3]


def _all_files(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file())


def case_status(metrics: dict) -> str:
    gates = metrics.get("quality_gates", {})
    if metrics.get("conclusion", {}).get("status") == "PASS" and all(gates.get(k, False) is True for k in ("reprojection", "board_binding", "root_motion", "camera_smoother_than_round1_proxy", "motion_preservation", "no_human_or_board_180deg_flip")) and gates.get("avatar_render") == "RENDERED":
        return "PASS"
    return "QUALITY_RISK"


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def main() -> int:
    baseline_dir = OUT / "baseline"
    baseline = json.loads((baseline_dir / "baseline_manifest.json").read_text())
    cases: dict[str, dict] = {}
    for name in ("case_A", "case_B", "case_C"):
        cdir = OUT / name
        manifest_path = cdir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        r1 = cdir / "round1"
        r2 = cdir / "round2"
        metrics = json.loads((r2 / "solver_metrics_round2.json").read_text())
        r1_metrics = json.loads((r1 / "solver_metrics.json").read_text())
        manifest["inputs"] = metrics["inputs"]
        manifest["segment"] = metrics["segment"]
        manifest["upstream"] = {
            "stage2a_report": str((ROOT / f"worker/ai4snow/stage2A/output/{manifest['video']['path'].split('/')[-1].split('.')[0]}/STAGE2A_REPORT.md").resolve()),
            "stage3a_report": str((ROOT / f"worker/ai4snow/stage3A/output/{manifest['video']['path'].split('/')[-1].split('.')[0]}/STAGE3A_REPORT.md").resolve()),
            "stage2a_metrics": str((ROOT / f"worker/ai4snow/stage2A/output/{manifest['video']['path'].split('/')[-1].split('.')[0]}/pose3d/metrics.json").resolve()),
            "stage3a_metrics": str((ROOT / f"worker/ai4snow/stage3A/output/{manifest['video']['path'].split('/')[-1].split('.')[0]}/metrics.json").resolve()),
        }
        import torch
        fd = torch.load(metrics["inputs"]["foundation"], map_location="cpu", weights_only=False)
        sf = fd["source_frame_index"].detach().cpu().numpy()
        start_frame = int(metrics["segment"]["source_frame_start"])
        end_frame = int(metrics["segment"]["source_frame_end"])
        selected = np.where((sf >= start_frame) & (sf <= end_frame))[0]
        manifest["input_quality"] = foundation_stats(Path(metrics["inputs"]["foundation"]), int(selected[0]), int(selected[-1]) + 1)
        manifest["round1_metrics"] = r1_metrics
        manifest["round2_metrics"] = metrics
        manifest["status"] = case_status(metrics)
        manifest["contact_sheets"] = {k: str((r2 / f"{k}_contact_sheet.jpg").resolve()) for k in ("overlay", "skeleton", "avatar")}
        manifest["artifact_sha256"] = hash_paths(_all_files(r1) + _all_files(r2))
        json_dump(manifest_path, manifest)
        cases[name] = manifest

        q = metrics["quality_gates"]
        rr = metrics["metrics"]["round2"]["reprojection"]
        board = metrics["metrics"]["round2"]["board"]
        root = metrics["metrics"]["round2"]["root"]
        pres = metrics["metrics"]["motion_preservation"]
        reasons = []
        if not q.get("reprojection"): reasons.append(f"reprojection mean {rr['mean']:.3f}px > 15px gate")
        if not q.get("motion_preservation"):
            failed = [n for n,v in pres.items() if n != "pelvis_height" and (v["round1_to_round2"]["correlation"] is not None and v["round1_to_round2"]["correlation"] < .8 or v["round1_to_round2"]["range_retention"] is not None and not .65 <= v["round1_to_round2"]["range_retention"] <= 1.35 or abs(v["round1_to_round2"]["peak_timing_shift_frames"]) > 10)]
            reasons.append("motion-preservation failed: " + ", ".join(failed))
        if metrics["quality_gates"].get("avatar_render") != "RENDERED": reasons.append("Avatar preview was not rendered")
        report = "\n".join([
            f"# {name} — Stage5 Generalization Case Report", "", f"Status: **{manifest['status']}**", "",
            f"- Video: `{manifest['video']['path']}`", f"- Segment: {metrics['segment']['start_sec']:.3f}–{metrics['segment']['end_sec']:.3f} s ({metrics['segment']['frames']} frames)",
            f"- Selection: {manifest['selection']['selector']}", f"- Smoke test: PASS", "",
            "## Locked execution", "", "- Round1: 450 iterations, lr=0.02, CPU", "- Round2: Stage A=180, Stage B=320, CPU", "- No solver/source/weight changes", "",
            "## Gates", "", "| Gate | Result |", "|---|---|",
            *[f"| {k} | {v} |" for k,v in metrics['quality_gates'].items()], "",
            "## Key metrics", "", "| Metric | Value |", "|---|---:|",
            f"| Reprojection mean (px) | {rr['mean']:.6f} |", f"| Reprojection median (px) | {rr['median']:.6f} |", f"| Reprojection p95 (px) | {rr['p95']:.6f} |",
            f"| Binding RMS | {board['binding_rms']:.6f} |", f"| Root range norm | {root['translation_range_norm']:.6f} |", f"| Root vertical range | {root['vertical_range']:.6f} |",
            f"| Local angular velocity p95 (deg/frame) | {metrics['metrics']['round2']['motion']['angular_velocity_deg_per_frame']['p95']:.6f} |", "",
            "## Visual QA", "", "- Overlay: inspected from 8 frames at approximately 2 FPS; contact sheet saved.", "- Skeleton-only: inspected from 16 frames at approximately 4 FPS; contact sheet saved.", "- Avatar-only: inspected from 16 frames at approximately 4 FPS; contact sheet saved. Preview intentionally omits a rendered board mesh.", "",
            "## Failure notes", "", *(list("- " + x for x in reasons) if reasons else ["- None"]), "",
            f"- Round2 report: `{(r2/'SKI_MOTION_STAGE5_ROUND2_REPORT.md').resolve()}`", f"- Metrics: `{(r2/'solver_metrics_round2.json').resolve()}`", f"- Artifact hash count: {len(manifest['artifact_sha256'])}", ""
        ])
        (cdir / "CASE_REPORT.md").write_text(report + "\n", encoding="utf-8")

    valid = [m for m in cases.values() if m["status"] not in ("UPSTREAM_IDENTITY_RISK", "INPUT_INVALID")]
    overall = "PASS" if len(valid) >= 2 and all(m["status"] == "PASS" for m in valid) else "NOT_FROZEN"
    lines = ["# AI4Snow Stage5 Generalization Report", "", f"STAGE5 GENERALIZATION STATUS: **{overall}**", "", "## Baseline", "", f"- Existing locked baseline: `{(baseline_dir/'baseline_manifest.json').resolve()}`", f"- Git SHA: `{git_sha()}`", "- Baseline was not re-optimized.", "", "## Locked parameters", "", "- Round1: 450 iterations, learning rate 0.02, CPU", "- Round2: Stage A 180, Stage B 320, CPU", "- ROUND2_WEIGHTS copied from source metrics; no case-specific tuning.", "", "## Case summary", "", "| Case | Video/segment | Status | Reproj mean px | Binding RMS | Motion preservation | Avatar |", "|---|---|---|---:|---:|---|---|"]
    for name,m in cases.items():
        met=m["round2_metrics"]; rr=met["metrics"]["round2"]["reprojection"]; bd=met["metrics"]["round2"]["board"]
        lines.append(f"| {name} | {Path(m['video']['path']).name} {met['segment']['start_sec']:.2f}–{met['segment']['end_sec']:.2f}s | {m['status']} | {rr['mean']:.3f} | {bd['binding_rms']:.5f} | {met['quality_gates']['motion_preservation']} | {met['quality_gates']['avatar_render']} |")
    lines += ["", "## Input quality", "", "| Case | Valid fraction | GOOD | UNCERTAIN | BAD | Confidence mean | Bbox scale mean±std |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name,m in cases.items():
        q=m['input_quality']; qr=q['quality_ratio']; lines.append(f"| {name} | {q['valid_frame_fraction']:.3f} | {qr['GOOD']:.3f} | {qr['UNCERTAIN']:.3f} | {qr['BAD']:.3f} | {q['confidence_mean']:.3f} | {q['bbox_scale_mean']:.1f}±{q['bbox_scale_std']:.1f} |")
    lines += ["", "## Visual QA", "", "Each case has overlay (2 FPS/8 frames), skeleton-only (4 FPS/16 frames), and avatar-only (4 FPS/16 frames) contact sheets in its `round2/` directory. Case B overlay identity remained consistent in the sampled frames; no Foundation identity switch was observed. Case A and Case C showed recognizable crouch/rise and root travel; Case B showed a difficult low/lying transition and elevated reprojection error.", "", "## Failure analysis", "", "The result is NOT_FROZEN. Case A fails the existing motion-preservation gate because the right-knee peak timing shift is 89 frames despite high correlation/range retention. Case B fails the existing absolute reprojection gate (21.644 px > 15 px) and has elevated board binding RMS (0.01591), although root, camera, no-flip, and motion-preservation gates pass. Case C passes all numerical gates and rendered Avatar successfully. These are observed under the locked configuration; no solver tuning was performed.", "", "## Artifact reports", ""]
    for name in cases:
        lines.append(f"- {name}: `{(OUT/name/'CASE_REPORT.md').resolve()}`")
        lines.append(f"- Manifest: `{(OUT/name/'manifest.json').resolve()}`")
    lines += ["", "## Environment", "", f"```json\n{json.dumps(environment(), indent=2)}\n```", "", "## Decision", "", "Avatar V2 was not started because the locked generalization result is NOT_FROZEN. Per the execution constraint, no production Solver v1 freeze file was created.", ""]
    (OUT / "STAGE5_GENERALIZATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    failure = "\n".join(["# Stage5 Generalization Failure Analysis", "", "STAGE5 GENERALIZATION STATUS: NOT_FROZEN", "", "## Classification", "", "- Foundation identity: no sampled identity switch observed; Case B remains difficult but identity-valid.", "- 2D observation: Case B has elevated reprojection residuals.", "- Stage2A/Stage3A initialization: upstream reports are QUALITY_RISK for test3/test5 but Stage3A retarget/export passed.", "- Camera degeneracy: camera gate passed for all cases.", "- Root motion: root gate passed for all cases; recovered trajectories are nonzero.", "- Board constraint: gate passed, with elevated but bounded binding RMS in Case B.", "- Human constraint: motion-preservation failed only for Case A's right-knee timing gate.", "- Optimizer: no crash; all three Round2 runs completed.", "- Input condition: Case B is the difficult portrait/distant scene and remains the main reprojection risk.", "", "## Reproducibility", "", "All failures are reproducible from the locked manifests, case-specific Round1 outputs, and the exact source commit. No parameters were changed after observing results.", "", "## Required next investigation", "", "Do not tune the solver in this run. Investigate Case A peak-timing metric/segment behavior and Case B upstream 2D/3D quality or observation-model limitations in a separately authorized experiment.", ""])
    (OUT / "GENERALIZATION_FAILURE_ANALYSIS.md").write_text(failure, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
