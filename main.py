#!/usr/bin/env python3
"""CLI Entry Point — Real-Time Face Detection and Tracking in Video.

Examples:
    # Live MacBook Pro webcam (YuNet 5-pt DNN + KCF + Kalman + CLAHE, 1280p HD)
    python main.py

    # Use ResNet-10 SSD detector with CSRT tracker
    python main.py --detector dnn --tracker csrt

    # Start with privacy blur or Before/After lighting split view
    python main.py --privacy-blur
    python main.py --split-view

    # Process a video file, save annotated output and export trajectories CSV
    python main.py --source video.mp4 --output outputs/tracked.mp4 --export-csv outputs/trajectories.csv --no-display
"""

from __future__ import annotations

import argparse

from src.pipeline import PipelineConfig, run_pipeline


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-time Face Detection and Tracking in Video (YuNet / ResNet-10 SSD / Haar + KCF / CSRT + Kalman)."
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (e.g. 0) or path to a video file (default: 0).",
    )
    parser.add_argument(
        "--detector",
        choices=("hybrid", "yunet", "dnn", "haar"),
        default="hybrid",
        help="Face detector: 'hybrid' (YuNet + ResNet-10 SSD adaptive fusion, default), 'yunet', 'dnn', or 'haar'.",
    )
    parser.add_argument(
        "--tracker",
        choices=("kcf", "csrt"),
        default="kcf",
        help="Lightweight CPU tracker: 'kcf' (fastest, default) or 'csrt' (higher scale/rotation accuracy).",
    )
    parser.add_argument(
        "--preprocess",
        choices=("clahe", "global", "none"),
        default="clahe",
        help="Phase 1 lighting standardization: 'clahe' (default), 'global' histogram equalization, or 'none'.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.55,
        help="Minimum confidence threshold for DNN face detections (default: 0.55).",
    )
    parser.add_argument(
        "--detect-interval",
        type=int,
        default=6,
        help="Run detector every N frames to discover new faces and correct drift (default: 6).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Max display frame width in pixels; 0 disables resizing (default: 1280).",
    )
    parser.add_argument(
        "--process-width",
        type=int,
        default=640,
        help="Working width for detection/tracking while rendering at full display resolution (default: 640).",
    )
    parser.add_argument(
        "--max-lost",
        type=int,
        default=12,
        help="Drop a track after N consecutive failed updates (default: 12).",
    )
    parser.add_argument(
        "--trail-length",
        type=int,
        default=64,
        help="Maximum trajectory points retained per face (default: 64).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save the annotated video (e.g. outputs/tracked.mp4).",
    )
    parser.add_argument(
        "--export-csv",
        default=None,
        help="Optional path to export per-frame face bounding boxes & trajectory CSV.",
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Hide 5-point facial landmarks overlay.",
    )
    parser.add_argument(
        "--privacy-blur",
        action="store_true",
        help="Start with real-time elliptical face privacy blur enabled.",
    )
    parser.add_argument(
        "--split-view",
        action="store_true",
        help="Start with Before/After lighting equalization split-screen comparison.",
    )
    parser.add_argument(
        "--no-inspector",
        action="store_true",
        help="Hide top-right live face thumbnail inspector cards.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring for live webcam preview.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable GUI window (headless batch video processing).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit (useful for quick tests).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = PipelineConfig(
        source=parse_source(args.source),
        detector=args.detector,
        tracker=args.tracker,
        preprocess=args.preprocess,
        confidence=args.confidence,
        detect_interval=args.detect_interval,
        max_width=args.width,
        process_width=args.process_width,
        max_lost_frames=args.max_lost,
        trajectory_length=args.trail_length,
        output_video=args.output,
        export_csv=args.export_csv,
        display=not args.no_display,
        max_frames=args.max_frames,
        show_landmarks=not args.no_landmarks,
        privacy_blur=args.privacy_blur,
        split_view=args.split_view,
        show_inspector=not args.no_inspector,
        mirror_webcam=not args.no_mirror,
    )
    stats = run_pipeline(config)
    print(
        f"[DONE] Processed {stats.frames_processed} frames in {stats.elapsed_seconds:.2f}s "
        f"({stats.avg_fps:.1f} FPS) | Unique Face IDs: {stats.unique_face_ids}"
    )
    if config.output_video:
        print(f"[DONE] Saved annotated video -> {config.output_video}")
    if config.export_csv:
        print(f"[DONE] Saved trajectory CSV  -> {config.export_csv} ({stats.total_trajectory_points} rows)")


if __name__ == "__main__":
    main()
