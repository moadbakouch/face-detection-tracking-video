"""End-to-End Video / Webcam Face Detection and Tracking Pipeline."""

from __future__ import annotations

import csv
import datetime as dt
import platform
import threading
import time
from collections import deque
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
    detector: DetectorType = "hybrid"
    tracker: TrackerType = "kcf"
    preprocess: PreprocessMode = "clahe"
    confidence: float = 0.55
    detect_interval: int = 6
    max_width: int = 1280
    process_width: int = 640
    max_lost_frames: int = 12
    trajectory_length: int = 64
    output_video: str | None = None
    export_csv: str | None = None
    display: bool = True
    max_frames: int | None = None
    show_landmarks: bool = True
    privacy_blur: bool = False
    split_view: bool = False
    show_inspector: bool = True
    mirror_webcam: bool = True


@dataclass
class PipelineStats:
    frames_processed: int
    elapsed_seconds: float
    avg_fps: float
    unique_face_ids: int
    total_trajectory_points: int


class _ThreadedCamera:
    """Low-latency background frame grabber for live webcams."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_seq = 0
        self._last_read_seq = 0
        self._alive = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._latest_frame = frame
                    self._latest_seq += 1
            else:
                failures += 1
                if failures > 40:
                    self._alive = False
                    break
                time.sleep(0.01)

    def read(self, timeout: float = 1.5) -> tuple[bool, np.ndarray | None]:
        deadline = time.perf_counter() + timeout
        while not self._stop.is_set():
            with self._lock:
                if self._latest_frame is not None and self._latest_seq != self._last_read_seq:
                    self._last_read_seq = self._latest_seq
                    return True, self._latest_frame.copy()
            if not self._alive or time.perf_counter() >= deadline:
                return False, None
            time.sleep(0.002)
        return False, None

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._cap.release()


def _probe_camera_frame(cap: cv2.VideoCapture, max_attempts: int = 12) -> np.ndarray | None:
    """Read initial warm-up frames from a live camera and return the first valid frame."""
    last_frame: np.ndarray | None = None
    for _ in range(max_attempts):
        ok, frame = cap.read()
        if ok and frame is not None:
            last_frame = frame
            if float(frame.mean()) >= 3.0:
                return frame
        time.sleep(0.04)
    return last_frame


def _configure_camera(cap: cv2.VideoCapture, target_width: int = 1280) -> None:
    """Request HD capture dimensions and minimal buffering for crisp live webcam rendering."""
    if target_width > 0:
        target_height = int(round(target_width * 9 / 16))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def open_video_source(source: str | int, preferred_width: int = 1280) -> tuple[cv2.VideoCapture, str | int]:
    """Open a webcam index or video file using AVFoundation on macOS for smooth capture.

    On macOS, camera index 0 can map to an idle Continuity Camera (black frames)
    while the built-in MacBook webcam is at index 1. When opening default index 0,
    automatically fall back to the next working non-black camera if index 0 is black.
    """
    if isinstance(source, int):
        is_macos = platform.system() == "Darwin"
        backend = cv2.CAP_AVFOUNDATION if is_macos else cv2.CAP_ANY

        cap = cv2.VideoCapture(source, backend) if is_macos else cv2.VideoCapture(source)
        if not cap.isOpened() and is_macos:
            cap = cv2.VideoCapture(source)

        if cap.isOpened():
            _configure_camera(cap, preferred_width)
            sample = _probe_camera_frame(cap)
            if sample is not None and float(sample.mean()) >= 3.0:
                return cap, source

            # Index 0 returned black/no frames (common with macOS Continuity Camera); try alternatives
            if source == 0:
                for alt_idx in (1, 2):
                    alt_cap = cv2.VideoCapture(alt_idx, backend) if is_macos else cv2.VideoCapture(alt_idx)
                    if not alt_cap.isOpened():
                        alt_cap.release()
                        continue
                    _configure_camera(alt_cap, preferred_width)
                    alt_sample = _probe_camera_frame(alt_cap, max_attempts=8)
                    if alt_sample is not None and float(alt_sample.mean()) >= 3.0:
                        cap.release()
                        print(f"[INFO] Camera {source} returned black frames; switched to camera {alt_idx}.")
                        return alt_cap, alt_idx
                    alt_cap.release()
            return cap, source
        return cap, source
    return cv2.VideoCapture(str(source)), source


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
        spawn_confidence=config.confidence,
    )

    cap, active_source = open_video_source(config.source, preferred_width=config.max_width)
    if not cap.isOpened():
        raise RuntimeError(
            f"Unable to open video source '{config.source}'. "
            "On macOS, ensure Terminal/IDE has Camera permission in System Settings > Privacy & Security > Camera."
        )

    is_live_camera = isinstance(active_source, int)
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 1.0 or source_fps > 120.0:
        source_fps = 30.0

    grabber: _ThreadedCamera | None = _ThreadedCamera(cap) if is_live_camera else None

    writer: cv2.VideoWriter | None = None
    live_rec_writer: cv2.VideoWriter | None = None
    live_rec_path: Path | None = None
    live_rec_start = 0.0

    record_history = config.export_csv is not None
    frame_idx = 0
    force_detect = True
    smoothed_fps = 0.0
    fps_history: deque[float] = deque(maxlen=60)
    unique_ids: set[int] = set()
    start_time = time.perf_counter()
    prev_tick = start_time
    window_name = "Face Detection & Tracking"

    # Interactive UI state
    show_landmarks = config.show_landmarks
    privacy_blur = config.privacy_blur
    split_view = config.split_view
    show_inspector = config.show_inspector
    show_hud = True
    toast_text: str | None = None
    toast_until = 0.0

    def notify(msg: str, duration: float = 1.8) -> None:
        nonlocal toast_text, toast_until
        toast_text = msg
        toast_until = time.perf_counter() + duration

    if config.display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        init_w = config.max_width if config.max_width > 0 else 1280
        cv2.resizeWindow(window_name, init_w, int(round(init_w * 9 / 16)))

    try:
        while True:
            if config.max_frames is not None and frame_idx >= config.max_frames:
                break

            if grabber is not None:
                ok, raw_frame = grabber.read()
            else:
                ok, raw_frame = cap.read()

            if not ok or raw_frame is None:
                break

            if is_live_camera and config.mirror_webcam:
                raw_frame = cv2.flip(raw_frame, 1)

            display_raw = resize_frame(raw_frame, config.max_width)
            disp_h, disp_w = display_raw.shape[:2]

            # Decoupled fast working frame for detection & KCF/CSRT tracking
            work_raw = (
                resize_frame(display_raw, config.process_width)
                if config.process_width > 0 and disp_w > config.process_width
                else display_raw
            )
            work_h, work_w = work_raw.shape[:2]
            coord_scale = (disp_w / float(work_w), disp_h / float(work_h))

            # Phase 1: Preprocessing (Histogram Equalization)
            work_processed = preprocessor.apply(work_raw)

            # Phase 2 & 3 & 4: Periodic Detection + Immediate Lost-Track Rescue + Kalman Tracking
            has_lost_track = any(t.lost_frames > 0 for t in multi_tracker.tracks.values())
            should_detect = (
                force_detect
                or frame_idx % max(1, config.detect_interval) == 0
                or len(multi_tracker.tracks) == 0
                or has_lost_track
            )

            if should_detect:
                hysteresis_floor = max(0.42, config.confidence - 0.12) if multi_tracker.tracks else config.confidence
                detections = detector.detect(
                    work_processed,
                    expected_faces=len(multi_tracker.tracks),
                    min_confidence=hysteresis_floor,
                )
                tracks = multi_tracker.update_with_detections(
                    work_processed, detections, frame_idx=frame_idx, record_history=record_history
                )
                force_detect = False
            else:
                tracks = multi_tracker.update_trackers(
                    work_processed, frame_idx=frame_idx, record_history=record_history
                )

            active_tracks = [t for t in tracks if t.lost_frames == 0]
            for t in active_tracks:
                unique_ids.add(t.track_id)

            now = time.perf_counter()
            dt_frame = max(now - prev_tick, 1e-6)
            prev_tick = now
            inst_fps = 1.0 / dt_frame
            smoothed_fps = inst_fps if smoothed_fps == 0.0 else (0.85 * smoothed_fps + 0.15 * inst_fps)
            fps_history.append(smoothed_fps)

            # Compose HD display frame
            if config.display or config.output_video or live_rec_writer is not None:
                if split_view:
                    disp_processed = preprocessor.apply(display_raw)
                    base_display = preprocessor.apply_split_comparison(display_raw, disp_processed)
                elif preprocessor.mode == "none":
                    base_display = display_raw
                elif work_w == disp_w:
                    base_display = work_processed
                else:
                    base_display = preprocessor.apply(display_raw)

                rendered = draw_tracks(
                    base_display,
                    active_tracks,
                    coord_scale=coord_scale,
                    show_landmarks=show_landmarks,
                    privacy_blur=privacy_blur,
                )

                active_toast = toast_text if now < toast_until else None
                if show_hud:
                    cam_label = f"CAM {active_source}" if is_live_camera else f"{disp_w}x{disp_h}"
                    rendered = draw_hud(
                        rendered,
                        fps=smoothed_fps,
                        detector_label=detector.label,
                        tracker_type=multi_tracker.tracker_type,
                        preprocess_mode=preprocessor.mode,
                        active_faces=len(active_tracks),
                        frame_idx=frame_idx,
                        show_controls=config.display,
                        fps_history=fps_history,
                        unique_faces=len(unique_ids),
                        camera_label=cam_label,
                        is_recording=live_rec_writer is not None,
                        recording_seconds=(now - live_rec_start) if live_rec_writer is not None else 0.0,
                        split_view=split_view,
                        toast_text=active_toast,
                        tracks=active_tracks,
                        clean_frame=display_raw,
                        coord_scale=coord_scale,
                        show_inspector=show_inspector and config.display,
                        privacy_blur=privacy_blur,
                    )

                if config.output_video:
                    if writer is None:
                        out_path = Path(config.output_video)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        rh, rw = rendered.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(out_path), fourcc, source_fps, (rw, rh))
                    writer.write(rendered)

                if live_rec_writer is not None:
                    live_rec_writer.write(rendered)

                if config.display:
                    cv2.imshow(window_name, rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):  # q or ESC
                        break
                    if key == ord("e"):
                        mode = preprocessor.cycle_mode()
                        notify(f"Lighting Equalization: {mode.upper()}")
                    elif key == ord("d"):
                        detector.toggle()
                        force_detect = True
                        notify(f"Detector: {detector.label}")
                    elif key == ord("t"):
                        trk = multi_tracker.toggle_tracker_type()
                        force_detect = True
                        notify(f"Tracker: {trk.upper()}")
                    elif key == ord("l"):
                        show_landmarks = not show_landmarks
                        notify(f"Facial Landmarks: {'ON' if show_landmarks else 'OFF'}")
                    elif key == ord("p"):
                        privacy_blur = not privacy_blur
                        notify(f"Privacy Blur: {'ON' if privacy_blur else 'OFF'}")
                    elif key == ord("b"):
                        split_view = not split_view
                        notify(f"Split Comparison: {'ON' if split_view else 'OFF'}")
                    elif key == ord("i"):
                        show_inspector = not show_inspector
                        notify(f"Face Inspector Cards: {'ON' if show_inspector else 'OFF'}")
                    elif key == ord("h"):
                        show_hud = not show_hud
                        if show_hud:
                            notify("HUD: Visible")
                    elif key == ord("c"):
                        multi_tracker.clear_trajectories()
                        notify("Trajectories Cleared")
                    elif key == ord("r"):
                        multi_tracker.reset()
                        force_detect = True
                        notify("Tracks Reset")
                    elif key == ord("w"):
                        if live_rec_writer is None:
                            ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                            live_rec_path = Path("outputs") / f"recording_{ts}.mp4"
                            live_rec_path.parent.mkdir(parents=True, exist_ok=True)
                            rh, rw = rendered.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            live_rec_writer = cv2.VideoWriter(
                                str(live_rec_path), fourcc, max(15.0, min(30.0, smoothed_fps)), (rw, rh)
                            )
                            live_rec_start = time.perf_counter()
                            notify(f"Recording Started -> {live_rec_path.name}")
                            print(f"[INFO] Recording started -> {live_rec_path}")
                        else:
                            live_rec_writer.release()
                            live_rec_writer = None
                            saved = live_rec_path.name if live_rec_path else "recording.mp4"
                            notify(f"Saved {saved}")
                            print(f"[INFO] Recording saved -> {live_rec_path}")
                    elif key == ord("v") and is_live_camera:
                        assert isinstance(active_source, int)
                        next_idx = 0 if active_source >= 1 else 1
                        is_macos = platform.system() == "Darwin"
                        new_cap = (
                            cv2.VideoCapture(next_idx, cv2.CAP_AVFOUNDATION)
                            if is_macos
                            else cv2.VideoCapture(next_idx)
                        )
                        if new_cap.isOpened():
                            _configure_camera(new_cap, config.max_width)
                            if grabber is not None:
                                grabber.release()
                            else:
                                cap.release()
                            cap = new_cap
                            grabber = _ThreadedCamera(cap)
                            active_source = next_idx
                            multi_tracker.reset()
                            force_detect = True
                            notify(f"Switched to Camera {active_source}")
                            print(f"[INFO] Switched to camera {active_source}")
                        else:
                            new_cap.release()
                            notify(f"Camera {next_idx} unavailable")
                    elif key == ord("s"):
                        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                        snap_path = Path("outputs") / f"snapshot_{ts}.png"
                        snap_path.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(snap_path), rendered)
                        notify(f"Saved {snap_path.name}")
                        print(f"[INFO] Saved snapshot: {snap_path}")

            frame_idx += 1
    finally:
        if grabber is not None:
            grabber.release()
        else:
            cap.release()
        if writer is not None:
            writer.release()
        if live_rec_writer is not None:
            live_rec_writer.release()
            print(f"[INFO] Recording saved -> {live_rec_path}")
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
