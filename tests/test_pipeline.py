"""Unit and end-to-end integration tests for the 4-phase Face Detection & Tracking pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import Detection, FaceDetector
from src.pipeline import PipelineConfig, run_pipeline
from src.preprocessing import FramePreprocessor
from src.tracker import MultiFaceTracker, compute_iou
from src.visualizer import draw_hud, draw_tracks


def _make_textured_frame(width: int = 320, height: int = 240, obj_x: int = 80, obj_y: int = 70) -> np.ndarray:
    """Create a synthetic frame with a high-texture moving patch suitable for KCF/CSRT tracking."""
    rng = np.random.default_rng(123)
    frame = rng.integers(20, 45, size=(height, width, 3), dtype=np.uint8)
    patch = np.zeros((64, 64, 3), dtype=np.uint8)
    patch[:, :] = (160, 190, 220)
    cv2.rectangle(patch, (8, 8), (56, 56), (40, 80, 180), 3)
    cv2.circle(patch, (22, 24), 6, (20, 20, 20), -1)
    cv2.circle(patch, (42, 24), 6, (20, 20, 20), -1)
    cv2.line(patch, (18, 44), (46, 44), (30, 30, 140), 3)
    frame[obj_y : obj_y + 64, obj_x : obj_x + 64] = patch
    return frame


@pytest.mark.parametrize("mode", ["clahe", "global", "none"])
def test_preprocessing_preserves_shape_and_dtype(mode: str) -> None:
    frame = _make_textured_frame()
    pre = FramePreprocessor(mode=mode)
    out = pre.apply(frame)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8


def test_preprocessing_cycle_mode() -> None:
    pre = FramePreprocessor(mode="clahe")
    assert pre.cycle_mode() == "global"
    assert pre.cycle_mode() == "none"
    assert pre.cycle_mode() == "clahe"


def test_compute_iou() -> None:
    assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 50, 50), (100, 100, 50, 50)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 100, 100), (50, 0, 100, 100)) == pytest.approx(1.0 / 3.0)


@pytest.mark.parametrize("tracker_type", ["kcf", "csrt"])
def test_multi_face_tracker_persists_id_and_trajectory(tracker_type: str) -> None:
    tracker = MultiFaceTracker(tracker_type=tracker_type)
    frame0 = _make_textured_frame(obj_x=60, obj_y=80)
    det0 = Detection(x=60, y=80, w=64, h=64, confidence=0.95)

    tracks = tracker.update_with_detections(frame0, [det0], frame_idx=0, record_history=True)
    assert len(tracks) == 1
    tid = tracks[0].track_id

    # Move target smoothly across 8 frames
    for idx in range(1, 9):
        frame = _make_textured_frame(obj_x=60 + idx * 4, obj_y=80 + idx * 2)
        tracks = tracker.update_trackers(frame, frame_idx=idx, record_history=True)
        assert len(tracks) == 1
        assert tracks[0].track_id == tid
        assert tracks[0].source == "TRACK"

    # Re-detect at final position and verify same persistent ID is preserved
    final_x, final_y = 60 + 8 * 4, 80 + 8 * 2
    final_frame = _make_textured_frame(obj_x=final_x, obj_y=final_y)
    det_final = Detection(x=final_x, y=final_y, w=64, h=64, confidence=0.98)
    tracks = tracker.update_with_detections(final_frame, [det_final], frame_idx=9, record_history=True)
    assert len(tracks) == 1
    assert tracks[0].track_id == tid
    assert len(tracks[0].trajectory) >= 5
    assert len(tracker.history_log) == 10


def test_detectors_load_and_run() -> None:
    frame = _make_textured_frame()
    for det_type in ("dnn", "yunet", "haar"):
        detector = FaceDetector(detector_type=det_type)
        results = detector.detect(frame)
        assert isinstance(results, list)


def test_visualizer_renders_without_mutating_input() -> None:
    frame = _make_textured_frame()
    original = frame.copy()
    tracker = MultiFaceTracker(tracker_type="kcf")
    tracks = tracker.update_with_detections(
        frame, [Detection(x=80, y=70, w=64, h=64, confidence=0.92)], frame_idx=0
    )
    rendered = draw_tracks(frame, tracks)
    rendered = draw_hud(
        rendered,
        fps=60.0,
        detector_label="ResNet-10 SSD (DNN)",
        tracker_type="kcf",
        preprocess_mode="clahe",
        active_faces=len(tracks),
        frame_idx=0,
    )
    assert rendered.shape == frame.shape
    assert np.array_equal(frame, original)


def test_end_to_end_video_pipeline_and_exports(tmp_path: Path) -> None:
    input_video = tmp_path / "sample.mp4"
    output_video = tmp_path / "tracked.mp4"
    output_csv = tmp_path / "trajectories.csv"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(input_video), fourcc, 30.0, (320, 240))
    for i in range(25):
        writer.write(_make_textured_frame(obj_x=40 + i * 5, obj_y=80))
    writer.release()

    cfg = PipelineConfig(
        source=str(input_video),
        detector="dnn",
        tracker="kcf",
        preprocess="clahe",
        detect_interval=10,
        output_video=str(output_video),
        export_csv=str(output_csv),
        display=False,
    )
    stats = run_pipeline(cfg)
    assert stats.frames_processed == 25
    assert stats.avg_fps > 0
    assert output_video.is_file() and output_video.stat().st_size > 0
    assert output_csv.is_file()
    with output_csv.open(encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == ["frame", "track_id", "x", "y", "w", "h", "cx", "cy", "confidence", "source"]
