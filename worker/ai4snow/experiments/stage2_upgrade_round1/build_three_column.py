#!/usr/bin/env python3
"""Create XS | Small | Original synchronized videos and contact sheets."""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
EXP = Path(__file__).resolve().parent
CASES = {
    "test2": {
        "small_video": EXP / "stage5/test2/round2/avatar_preview_round2.mp4",
        "small_motion": EXP / "stage5/test2/round2/optimized_avatar_motion.npz",
        "xs_video": ROOT / "worker/ai4snow/output/avatar_preview_validation/test2/avatar_preview.mp4",
        "xs_motion": ROOT / "worker/ai4snow/output/avatar_preview_validation/test2/stage5_round2/optimized_avatar_motion.npz",
        "source": ROOT / "worker/ai4snow/input/test2.MP4",
    },
    "test3": {
        "small_video": EXP / "stage5/test3/round2/avatar_preview_round2.mp4",
        "small_motion": EXP / "stage5/test3/round2/optimized_avatar_motion.npz",
        "xs_video": ROOT / "worker/ai4snow/ski_motion/output/generalization/case_B/round2/avatar_preview_round2.mp4",
        "xs_motion": ROOT / "worker/ai4snow/ski_motion/output/generalization/case_B/round2/optimized_avatar_motion.npz",
        "source": ROOT / "worker/ai4snow/input/test3.mov",
    },
    "test5": {
        "small_video": EXP / "stage5/test5/round2/avatar_preview_round2.mp4",
        "small_motion": EXP / "stage5/test5/round2/optimized_avatar_motion.npz",
        "xs_video": ROOT / "worker/ai4snow/ski_motion/output/generalization/case_C/round2/avatar_preview_round2.mp4",
        "xs_motion": ROOT / "worker/ai4snow/ski_motion/output/generalization/case_C/round2/optimized_avatar_motion.npz",
        "source": ROOT / "worker/ai4snow/input/test5.mov",
    },
}
PANEL = (480, 540)


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise RuntimeError(f"cannot open {path}")
    return cap


def fit(frame):
    w, h = PANEL; sh, sw = frame.shape[:2]; scale = min(w / sw, h / sh)
    resized = cv2.resize(frame, (max(1, round(sw * scale)), max(1, round(sh * scale))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), (18, 18, 18), np.uint8)
    y, x = (h - resized.shape[0]) // 2, (w - resized.shape[1]) // 2
    out[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    return out


def text(frame, label, xy, scale=0.65):
    cv2.putText(frame, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, label, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 245), 1, cv2.LINE_AA)


def main():
    for case, cfg in CASES.items():
        with np.load(cfg["small_motion"], allow_pickle=False) as sm, np.load(cfg["xs_motion"], allow_pickle=False) as xs:
            small_frames = np.asarray(sm["source_frame_index"], dtype=np.int64)
            xs_frames = np.asarray(xs["source_frame_index"], dtype=np.int64)
            timestamps = np.asarray(sm.get("source_timestamps", sm.get("timestamps")), dtype=np.float64)
        if not np.array_equal(small_frames, xs_frames):
            raise RuntimeError(f"{case}: XS/Small source frame sets differ")
        n = len(small_frames)
        caps = [open_video(cfg["xs_video"]), open_video(cfg["small_video"]), open_video(cfg["source"])]
        out_dir = EXP / case; out_dir.mkdir(parents=True, exist_ok=True)
        fps = (n - 1) / max(float(timestamps[-1] - timestamps[0]), 1e-9)
        writer = cv2.VideoWriter(str(out_dir / "xs_vs_small_vs_original.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (PANEL[0] * 3, PANEL[1]))
        if not writer.isOpened(): raise RuntimeError(f"cannot create output for {case}")
        samples = set(np.linspace(0, n - 1, 10, dtype=np.int64).tolist()); contact = []
        for i, source_frame in enumerate(small_frames):
            frames = []
            for cap, index in zip(caps, (i, i, int(source_frame))):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index); ok, frame = cap.read()
                if not ok: raise RuntimeError(f"{case}: cannot read frame {index}")
                frames.append(fit(frame))
            panel = np.hstack(frames)
            text(panel, "MotionAGFormer-XS | 27f", (16, 34)); text(panel, "MotionAGFormer-Small | 81f", (PANEL[0] + 16, 34)); text(panel, "Original", (2 * PANEL[0] + 16, 34))
            text(panel, f"{case}  {timestamps[i]:.3f}s", (16, PANEL[1] - 14), 0.48)
            writer.write(panel)
            if i in samples: contact.append(panel)
        writer.release(); [cap.release() for cap in caps]
        rows = []
        for r in range(0, len(contact), 3):
            row = contact[r:r+3]
            if len(row) < 3:
                row = row + [np.full_like(contact[0], (18, 18, 18))] * (3 - len(row))
            rows.append(np.hstack(row))
        sheet = np.vstack(rows)
        cv2.imwrite(str(out_dir / "xs_vs_small_vs_original_contact_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_dir / "sync.json").write_text(json.dumps({"case": case, "frames": n, "fps": fps, "timestamp_start": float(timestamps[0]), "timestamp_end": float(timestamps[-1]), "source_frame_start": int(small_frames[0]), "source_frame_end": int(small_frames[-1]), "status": "PASS", "panels": ["XS", "Small", "Original"]}, indent=2) + "\n")


if __name__ == "__main__": main()
