"""Unit and end-to-end integration tests for the enhanced 4-phase Face Detection & Tracking pipeline."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import (
    Detection,
    FaceDetector,
    _enhance_low_light,
    _fuse_detections,
    _is_valid_face_geometry,
    _nms_detections,
)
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


def test_preprocessing_split_comparison() -> None:
    raw = _make_textured_frame()
    pre = FramePreprocessor(mode="clahe")
    proc = pre.apply(raw)
    split = pre.apply_split_comparison(raw, proc)
    assert split.shape == raw.shape
    assert split.dtype == np.uint8


def test_compute_iou() -> None:
    assert compute_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 50, 50), (100, 100, 50, 50)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 100, 100), (50, 0, 100, 100)) == pytest.approx(1.0 / 3.0)


def test_nms_deduplicates_overlapping_detections() -> None:
    dets = [
        Detection(x=50, y=50, w=80, h=80, confidence=0.92),
        Detection(x=54, y=52, w=78, h=80, confidence=0.71),
        Detection(x=200, y=50, w=70, h=70, confidence=0.88),
    ]
    kept = _nms_detections(dets, iou_threshold=0.4)
    assert len(kept) == 2
    assert kept[0].confidence == pytest.approx(0.92)


def test_detection_roll_degrees() -> None:
    lm = ((100, 100), (140, 100), (120, 120), (108, 135), (132, 135))
    det = Detection(x=80, y=70, w=80, h=90, confidence=0.95, landmarks=lm)
    assert det.roll_degrees == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize("tracker_type", ["kcf", "csrt"])
def test_multi_face_tracker_persists_id_and_trajectory(tracker_type: str) -> None:
    tracker = MultiFaceTracker(tracker_type=tracker_type)
    frame0 = _make_textured_frame(obj_x=60, obj_y=80)
    lm0 = ((82, 104), (102, 104), (92, 114), (84, 124), (100, 124))
    det0 = Detection(x=60, y=80, w=64, h=64, confidence=0.95, landmarks=lm0)

    tracks = tracker.update_with_detections(frame0, [det0], frame_idx=0, record_history=True)
    assert len(tracks) == 1
    tid = tracks[0].track_id
    assert tracks[0].landmarks == lm0

    # Move target smoothly across 8 frames
    for idx in range(1, 9):
        frame = _make_textured_frame(obj_x=60 + idx * 4, obj_y=80 + idx * 2)
        tracks = tracker.update_trackers(frame, frame_idx=idx, record_history=True)
        assert len(tracks) == 1
        assert tracks[0].track_id == tid
        assert tracks[0].source == "TRACK"
        assert tracks[0].landmarks is not None

    # Re-detect at final position and verify same persistent ID is preserved
    final_x, final_y = 60 + 8 * 4, 80 + 8 * 2
    final_frame = _make_textured_frame(obj_x=final_x, obj_y=final_y)
    det_final = Detection(x=final_x, y=final_y, w=64, h=64, confidence=0.98)
    tracks = tracker.update_with_detections(final_frame, [det_final], frame_idx=9, record_history=True)
    assert len(tracks) == 1
    assert tracks[0].track_id == tid
    assert len(tracks[0].trajectory) >= 5
    assert len(tracker.history_log) == 10


def test_short_term_reid_recovers_id_after_brief_occlusion() -> None:
    tracker = MultiFaceTracker(tracker_type="kcf", max_lost_frames=2, reid_memory_frames=60)
    frame = _make_textured_frame(obj_x=80, obj_y=70)
    det = Detection(x=80, y=70, w=64, h=64, confidence=0.95)

    tracks = tracker.update_with_detections(frame, [det], frame_idx=0)
    original_id = tracks[0].track_id

    # Simulate brief occlusion (empty detections until pruned into Re-ID gallery)
    for fidx in range(1, 5):
        tracker.update_with_detections(frame, [], frame_idx=fidx)
    assert len(tracker.tracks) == 0

    # Face reappears nearby -> should recover original Face ID
    recovered = tracker.update_with_detections(frame, [det], frame_idx=6)
    assert len(recovered) == 1
    assert recovered[0].track_id == original_id


def test_detectors_load_and_run() -> None:
    frame = _make_textured_frame()
    for det_type in ("hybrid", "dnn", "yunet", "haar"):
        detector = FaceDetector(detector_type=det_type)
        results = detector.detect(frame)
        assert isinstance(results, list)


def test_hybrid_fusion_preserves_landmarks_and_rescues_secondary() -> None:
    lm = ((100, 100), (130, 100), (115, 118), (105, 132), (125, 132))
    primary = [Detection(x=80, y=70, w=70, h=85, confidence=0.82, landmarks=lm)]
    secondary = [
        Detection(x=82, y=72, w=72, h=86, confidence=0.88),
        Detection(x=240, y=90, w=64, h=76, confidence=0.79),  # profile rescue face
    ]
    fused = _fuse_detections(primary, secondary)
    assert len(fused) == 2
    with_lm = [d for d in fused if d.landmarks is not None]
    assert len(with_lm) == 1
    assert with_lm[0].confidence > 0.88


def test_face_geometry_filter_and_low_light_rescue() -> None:
    # Valid face box
    assert _is_valid_face_geometry((80, 60, 100, 120), 640, 360)
    # Invalid extreme aspect ratio
    assert not _is_valid_face_geometry((10, 10, 260, 40), 640, 360)
    # Invalid full-frame artifact
    assert not _is_valid_face_geometry((0, 0, 635, 355), 640, 360)
    # Invalid upside-down landmarks (mouth above eyes)
    bad_lm = ((110, 150), (150, 150), (130, 130), (115, 90), (145, 90))
    assert not _is_valid_face_geometry((80, 60, 100, 120), 640, 360, landmarks=bad_lm)

    dark = np.full((64, 64, 3), 25, dtype=np.uint8)
    lifted = _enhance_low_light(dark)
    assert float(lifted.mean()) > float(dark.mean()) * 1.5

    bright = np.full((64, 64, 3), 140, dtype=np.uint8)
    assert _enhance_low_light(bright) is bright


def test_tracker_confidence_hysteresis() -> None:
    tracker = MultiFaceTracker(tracker_type="kcf", spawn_confidence=0.60)
    frame = _make_textured_frame(obj_x=80, obj_y=70)
    # Borderline detection below spawn_confidence should NOT create a new ID
    weak_det = Detection(x=80, y=70, w=64, h=64, confidence=0.48)
    assert tracker.update_with_detections(frame, [weak_det], frame_idx=0) == []

    # Strong detection spawns ID #1
    strong_det = Detection(x=80, y=70, w=64, h=64, confidence=0.85)
    tracks = tracker.update_with_detections(frame, [strong_det], frame_idx=1)
    assert len(tracks) == 1
    tid = tracks[0].track_id

    # Existing track stays locked even when confidence dips to 0.48
    tracks = tracker.update_with_detections(frame, [weak_det], frame_idx=2)
    assert len(tracks) == 1
    assert tracks[0].track_id == tid


@pytest.mark.parametrize("size", [(320, 240), (1280, 720)])
def test_visualizer_renders_without_mutating_input(size: tuple[int, int]) -> None:
    w, h = size
    frame = _make_textured_frame(width=w, height=h, obj_x=80, obj_y=70)
    original = frame.copy()
    lm = ((102, 94), (122, 94), (112, 104), (104, 114), (120, 114))
    tracker = MultiFaceTracker(tracker_type="kcf")
    tracks = tracker.update_with_detections(
        frame, [Detection(x=80, y=70, w=64, h=64, confidence=0.92, landmarks=lm)], frame_idx=0
    )
    rendered = draw_tracks(frame, tracks, show_landmarks=True, privacy_blur=True)
    rendered = draw_hud(
        rendered,
        fps=58.4,
        detector_label="YuNet (ONNX + 5-pt)",
        tracker_type="kcf",
        preprocess_mode="clahe",
        active_faces=len(tracks),
        frame_idx=12,
        fps_history=[30.0, 42.5, 55.0, 58.4],
        unique_faces=1,
        camera_label="CAM 1",
        is_recording=True,
        recording_seconds=4.2,
        split_view=True,
        toast_text="Privacy Blur: ON",
        tracks=tracks,
        clean_frame=frame,
        show_inspector=True,
        privacy_blur=True,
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
