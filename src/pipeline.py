"""End-to-End Video / Webcam Face Detection and Tracking Pipeline."""

from __future__ import annotations

import csv
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.detector import DetectorType, FaceDetector
from src.preprocessing import FramePreprocessor, PreprocessMode
from src.tracker import MultiFaceTracker, TrackerType
from src.visualizer import draw_hud, draw_tracks


@dataclass
class PipelineConfig:
    source: str | int = 0
    detector: DetectorType = "dnn"
    tracker: TrackerType = "kcf"
    preprocess: PreprocessMode = "clahe"
    confidence: float = 0.55
    detect_interval: int = 15
    max_width: int = 960
    max_lost_frames: int = 12
    trajectory_length: int = 64
    output_video: str | None = None
    export_csv: str | None = None
    display: bool = True
    max_frames: int | None = None


@dataclass
class PipelineStats:
    frames_processed: int
    elapsed_seconds: float
    avg_fps: float
    unique_face_ids: int
    total_trajectory_points: int


def open_video_source(source: str | int) -> cv2.VideoCapture:
    """Open a webcam index or video file using AVFoundation on macOS for smooth capture."""
    if isinstance(source, int):
        if platform.system() == "Darwin":
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                return cap
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(str(source))


def resize_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale wide frames while preserving aspect ratio for real-time performance."""
    if max_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def export_trajectories_csv(path: str | Path, tracker: MultiFaceTracker) -> Path:
    """Write recorded face bounding boxes and trajectory coordinates to CSV."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "x", "y", "w", "h", "cx", "cy", "confidence", "source"])
        for rec in tracker.history_log:
            writer.writerow(
                [
                    rec.frame_idx,
                    rec.track_id,
                    rec.x,
                    rec.y,
                    rec.w,
                    rec.h,
                    rec.cx,
                    rec.cy,
                    rec.confidence,
                    rec.source,
                ]
            )
    return out_path


def run_pipeline(config: PipelineConfig) -> PipelineStats:
    """Run the full 4-phase face detection & tracking pipeline on a camera or video."""
    preprocessor = FramePreprocessor(mode=config.preprocess)
    detector = FaceDetector(
        detector_type=config.detector,
        confidence_threshold=config.confidence,
    )
    multi_tracker = MultiFaceTracker(
        tracker_type=config.tracker,
        max_lost_frames=config.max_lost_frames,
        trajectory_length=config.trajectory_length,
    )

    cap = open_video_source(config.source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video source '{config.source}'. "
            "On macOS, ensure Terminal/IDE has Camera permission in System Settings > Privacy & Security > Camera."
        )

    writer: cv2.VideoWriter | None = None
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 1.0 or source_fps > 120.0:
        source_fps = 30.0

    record_history = config.export_csv is not None
    frame_idx = 0
    force_detect = True
    smoothed_fps = 0.0
    unique_ids: set[int] = set()
    start_time = time.perf_counter()
    prev_tick = start_time
    window_name = "Face Detection & Tracking (Press 'q' to Quit)"

    try:
        while True:
            if config.max_frames is not None and frame_idx >= config.max_frames:
                break

            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                break

            frame = resize_frame(raw_frame, config.max_width)

            # Phase 1: Preprocessing (Histogram Equalization)
            processed = preprocessor.apply(frame)

            # Phase 2 & 3 & 4: Periodic Detection + Continuous KCF/CSRT Tracking
            should_detect = (
                force_detect
                or frame_idx % max(1, config.detect_interval) == 0
                or len(multi_tracker.tracks) == 0
            )

            if should_detect:
                detections = detector.detect(processed)
                tracks = multi_tracker.update_with_detections(
                    processed, detections, frame_idx=frame_idx, record_history=record_history
                )
                force_detect = False
            else:
                tracks = multi_tracker.update_trackers(
                    processed, frame_idx=frame_idx, record_history=record_history
                )

            active_tracks = [t for t in tracks if t.lost_frames == 0]
            for t in active_tracks:
                unique_ids.add(t.track_id)

            now = time.perf_counter()
            dt = max(now - prev_tick, 1e-6)
            prev_tick = now
            inst_fps = 1.0 / dt
            smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.85 * smoothed_fps + 0.15 * inst_fps)

            rendered = draw_tracks(processed, active_tracks)
            rendered = draw_hud(
                rendered,
                fps=smoothed_fps,
                detector_label=detector.label,
                tracker_type=multi_tracker.tracker_type,
                preprocess_mode=preprocessor.mode,
                active_faces=len(active_tracks),
                frame_idx=frame_idx,
                show_controls=config.display,
            )

            if config.output_video:
                if writer is None:
                    out_path = Path(config.output_video)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = rendered.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, source_fps, (w, h))
                writer.write(rendered)

            if config.display:
                cv2.imshow(window_name, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or ESC
                    break
                if key == ord("e"):
                    preprocessor.cycle_mode()
                elif key == ord("d"):
                    detector.toggle()
                    force_detect = True
                elif key == ord("t"):
                    multi_tracker.toggle_tracker_type()
                    force_detect = True
                elif key == ord("c"):
                    multi_tracker.clear_trajectories()
                elif key == ord("r"):
                    multi_tracker.reset()
                    force_detect = True
                elif key == ord("s"):
                    snap_name = f"snapshot_frame_{frame_idx:05d}.png"
                    cv2.imwrite(snap_name, rendered)
                    print(f"[INFO] Saved snapshot: {snap_name}")

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if config.display:
            cv2.destroyAllWindows()

    if config.export_csv:
        export_trajectories_csv(config.export_csv, multi_tracker)

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    return PipelineStats(
        frames_processed=frame_idx,
        elapsed_seconds=elapsed,
        avg_fps=frame_idx / elapsed,
        unique_face_ids=len(unique_ids),
        total_trajectory_points=len(multi_tracker.history_log),
    )
