#!/usr/bin/env python3
"""Benchmark Detector x Tracker x Preprocessing combinations on CPU.

Produces a Markdown summary table (FPS, ms/frame, unique IDs) suitable for
evaluating performance on Apple Silicon (e.g. MacBook Pro M4) or any video file
from the YouTube Faces / CelebA datasets.

Usage:
    python scripts/benchmark.py --source path/to/video.mp4
    python scripts/benchmark.py --frames 120   # uses an auto-generated synthetic video
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is importable when invoked as `python scripts/benchmark.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import PipelineConfig, run_pipeline


def generate_synthetic_video(path: Path, num_frames: int = 90, width: int = 640, height: int = 360) -> Path:
    """Create a smooth synthetic video with moving textured ellipses for repeatable CPU timing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (width, height))
    rng = np.random.default_rng(42)
    bg = rng.integers(35, 65, size=(height, width, 3), dtype=np.uint8)
    for i in range(num_frames):
        frame = bg.copy()
        cx = int(140 + (width - 280) * (i / max(1, num_frames - 1)))
        cy = int(height // 2 + 45 * np.sin(i * 0.15))
        cv2.ellipse(frame, (cx, cy), (42, 54), 0, 0, 360, (175, 195, 225), -1)
        cv2.circle(frame, (cx - 15, cy - 12), 5, (35, 35, 35), -1)
        cv2.circle(frame, (cx + 15, cy - 12), 5, (35, 35, 35), -1)
        cv2.ellipse(frame, (cx, cy + 16), (14, 7), 0, 0, 180, (60, 60, 120), 2)
        writer.write(frame)
    writer.release()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Face Detection & Tracking configurations.")
    parser.add_argument("--source", default=None, help="Path to a video file (optional).")
    parser.add_argument("--frames", type=int, default=120, help="Maximum frames to evaluate per run.")
    parser.add_argument("--detect-interval", type=int, default=15, help="Detection cadence in frames.")
    args = parser.parse_args()

    tmp_dir = None
    if args.source:
        video_path = Path(args.source)
    else:
        tmp_dir = tempfile.TemporaryDirectory()
        video_path = generate_synthetic_video(Path(tmp_dir.name) / "synthetic.mp4", num_frames=args.frames)

    detectors = ("hybrid", "yunet", "dnn", "haar") if hasattr(cv2.dnn, "readNetFromCaffe") else ("yunet", "haar")
    trackers = ("kcf", "csrt")

    print(f"Benchmarking on `{video_path.name}` (up to {args.frames} frames, detect_interval={args.detect_interval}):\n")
    print("| Detector | Tracker | Preprocess | Frames | Avg FPS | Avg ms/frame | Unique IDs |")
    print("|----------|---------|------------|-------:|--------:|-------------:|-----------:|")

    for det in detectors:
        for trk in trackers:
            cfg = PipelineConfig(
                source=str(video_path),
                detector=det,
                tracker=trk,
                preprocess="clahe",
                detect_interval=args.detect_interval,
                display=False,
                max_frames=args.frames,
            )
            stats = run_pipeline(cfg)
            ms_per_frame = 1000.0 / max(stats.avg_fps, 1e-6)
            print(
                f"| `{det}` | `{trk}` | `clahe` | {stats.frames_processed} | "
                f"{stats.avg_fps:.1f} | {ms_per_frame:.2f} | {stats.unique_face_ids} |"
            )

    if tmp_dir is not None:
        tmp_dir.cleanup()


if __name__ == "__main__":
    main()
