"""Phase 3 & 4: Lightweight CPU Tracking (KCF / CSRT), Kalman Smoothing & Multi-Face Re-ID.

Implements an enhanced hybrid Detect-then-Track architecture:
- Periodically invokes the face detector (every ``detect_interval`` frames or when
  all tracks are lost) to discover new faces, refresh facial landmarks, and correct drift.
- Tracks each face frame-by-frame with OpenCV's lightweight CPU correlation-filter
  trackers (``kcf`` for maximum FPS or ``csrt`` for higher scale/rotation robustness).
- Applies a 2D Constant-Velocity Kalman Filter per face to eliminate bounding-box
  jitter and predict trajectories across brief occlusions.
- Extracts a compact central-face HSV appearance signature for short-term Re-ID so
  a face that briefly turns away or leaves the frame keeps its original persistent ID.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from src.detector import Detection, Landmarks5

TrackerType = Literal["kcf", "csrt"]


def create_cv_tracker(tracker_type: TrackerType):
    """Instantiate an OpenCV KCF or CSRT tracker across OpenCV 4.x and 5.x APIs."""
    if tracker_type == "kcf":
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerKCF_create"):
            return cv2.legacy.TrackerKCF_create()
        raise RuntimeError(
            "KCF tracker is unavailable. Install `opencv-contrib-python` instead of `opencv-python`."
        )

    if tracker_type == "csrt":
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
        raise RuntimeError(
            "CSRT tracker is unavailable. Install `opencv-contrib-python` instead of `opencv-python`."
        )

    raise ValueError(f"Unsupported tracker_type '{tracker_type}'. Use 'kcf' or 'csrt'.")


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection over Union (IoU) for two ``(x, y, w, h)`` bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    union_area = aw * ah + bw * bh - inter_area
    return inter_area / float(union_area) if union_area > 0 else 0.0


def _sanitize_bbox(
    bbox: tuple[float, float, float, float], frame_shape: tuple[int, ...]
) -> tuple[int, int, int, int] | None:
    height, width = frame_shape[:2]
    x, y, w, h = (int(round(v)) for v in bbox)
    x1 = max(0, min(x, width - 1))
    y1 = max(0, min(y, height - 1))
    x2 = max(0, min(x + w, width))
    y2 = max(0, min(y + h, height))
    cw, ch = x2 - x1, y2 - y1
    if cw < 12 or ch < 12:
        return None
    return (x1, y1, cw, ch)


def _compute_appearance_hist(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """Compute a normalized Hue-Saturation histogram of the inner 60% of a face crop."""
    fh, fw = frame.shape[:2]
    x, y, w, h = bbox
    # Focus on inner face region to avoid background contamination
    mx = int(w * 0.2)
    my = int(h * 0.2)
    x1 = max(0, x + mx)
    y1 = max(0, y + my)
    x2 = min(fw, x + w - mx)
    y2 = min(fh, y + h - my)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def _compare_appearance(hist_a: np.ndarray | None, hist_b: np.ndarray | None) -> float:
    """Return similarity in [0, 1] blending HSV histogram correlation and Bhattacharyya distance."""
    if hist_a is None or hist_b is None:
        return 0.0
    corr = max(0.0, min(1.0, (float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL)) + 1.0) * 0.5))
    bhatt = max(0.0, min(1.0, 1.0 - float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA))))
    return 0.60 * corr + 0.40 * bhatt


class _BBoxKalman:
    """2D constant-velocity Kalman filter over ``[cx, cy, w, h, vx, vy, vw, vh]``."""

    def __init__(self, bbox: tuple[int, int, int, int]) -> None:
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0],
                [0, 0, 1, 0, 0, 0, 1, 0],
                [0, 0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 0, 0.85, 0, 0, 0],
                [0, 0, 0, 0, 0, 0.85, 0, 0],
                [0, 0, 0, 0, 0, 0, 0.70, 0],
                [0, 0, 0, 0, 0, 0, 0, 0.70],
            ],
            dtype=np.float32,
        )
        self.kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)
        self.kf.processNoiseCov = np.diag([1.0, 1.0, 0.5, 0.5, 0.4, 0.4, 0.15, 0.15]).astype(np.float32) * 0.15
        self.kf.measurementNoiseCov = np.diag([2.5, 2.5, 6.0, 6.0]).astype(np.float32)
        self.kf.errorCovPost = np.eye(8, dtype=np.float32) * 2.0

        cx, cy, w, h = self._to_center(bbox)
        self.kf.statePost = np.array([[cx], [cy], [w], [h], [0], [0], [0], [0]], dtype=np.float32)

    @staticmethod
    def _to_center(bbox: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        x, y, w, h = bbox
        return (x + w * 0.5, y + h * 0.5, float(w), float(h))

    @staticmethod
    def _to_bbox(state: np.ndarray) -> tuple[float, float, float, float]:
        cx, cy, w, h = float(state[0, 0]), float(state[1, 0]), max(12.0, float(state[2, 0])), max(12.0, float(state[3, 0]))
        return (cx - w * 0.5, cy - h * 0.5, w, h)

    def predict(self) -> tuple[float, float, float, float]:
        pred = self.kf.predict()
        return self._to_bbox(pred)

    def correct(self, bbox: tuple[int, int, int, int]) -> tuple[float, float, float, float]:
        cx, cy, w, h = self._to_center(bbox)
        meas = np.array([[cx], [cy], [w], [h]], dtype=np.float32)
        est = self.kf.correct(meas)
        return self._to_bbox(est)


def _transform_landmarks(
    landmarks: Landmarks5 | None,
    old_bbox: tuple[int, int, int, int],
    new_bbox: tuple[int, int, int, int],
) -> Landmarks5 | None:
    """Propagate 5-point landmarks smoothly from ``old_bbox`` to ``new_bbox``."""
    if landmarks is None:
        return None
    ox, oy, ow, oh = old_bbox
    nx, ny, nw, nh = new_bbox
    if ow <= 0 or oh <= 0:
        return None
    sx = nw / float(ow)
    sy = nh / float(oh)
    pts = tuple(
        (int(round(nx + (px - ox) * sx)), int(round(ny + (py - oy) * sy)))
        for px, py in landmarks
    )
    return pts  # type: ignore[return-value]


@dataclass
class _LostGalleryEntry:
    """Short-term memory of a recently lost track for fast appearance Re-ID."""

    track_id: int
    last_bbox: tuple[int, int, int, int]
    appearance: np.ndarray
    lost_at_frame: int
    first_seen: float
    total_frames: int
    trajectory: deque[tuple[int, int]]


@dataclass
class FaceTrack:
    """State and trajectory history of a single tracked face."""

    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    tracker: object
    trajectory: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=64))
    lost_frames: int = 0
    total_frames: int = 1
    source: Literal["DETECT", "TRACK"] = "DETECT"
    landmarks: Landmarks5 | None = None
    first_seen: float = field(default_factory=time.perf_counter)
    appearance: np.ndarray | None = field(default=None, repr=False)
    kalman: _BBoxKalman | None = field(default=None, repr=False)

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)

    @property
    def velocity(self) -> tuple[float, float]:
        """Smoothed recent displacement vector ``(dx, dy)`` in pixels per frame."""
        if len(self.trajectory) < 2:
            return (0.0, 0.0)
        window = min(6, len(self.trajectory) - 1)
        x_old, y_old = self.trajectory[-1 - window]
        x_now, y_now = self.trajectory[-1]
        return ((x_now - x_old) / window, (y_now - y_old) / window)

    @property
    def dwell_seconds(self) -> float:
        """Elapsed wall-clock seconds since this Face ID was first acquired."""
        return max(0.0, time.perf_counter() - self.first_seen)

    @property
    def roll_degrees(self) -> float | None:
        """Estimated head roll angle in degrees from eye landmarks."""
        if not self.landmarks or len(self.landmarks) < 2:
            return None
        (rx, ry), (lx, ly) = self.landmarks[0], self.landmarks[1]
        dx = lx - rx
        dy = ly - ry
        if dx == 0 and dy == 0:
            return 0.0
        if dx < 0:
            dx, dy = -dx, -dy
        return math.degrees(math.atan2(dy, dx))


@dataclass(frozen=True)
class TrajectoryRecord:
    """Structured per-frame trajectory sample for CSV/JSON export."""

    frame_idx: int
    track_id: int
    x: int
    y: int
    w: int
    h: int
    cx: int
    cy: int
    confidence: float
    source: str


class MultiFaceTracker:
    """Coordinates periodic detection with continuous KCF/CSRT tracking, Kalman smoothing & Re-ID."""

    def __init__(
        self,
        tracker_type: TrackerType = "kcf",
        iou_threshold: float = 0.22,
        max_lost_frames: int = 12,
        trajectory_length: int = 64,
        reid_memory_frames: int = 240,
        reid_threshold: float = 0.68,
        spawn_confidence: float = 0.55,
    ) -> None:
        if tracker_type not in ("kcf", "csrt"):
            raise ValueError(f"Unsupported tracker_type '{tracker_type}'. Use 'kcf' or 'csrt'.")
        self.tracker_type: TrackerType = tracker_type
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.trajectory_length = trajectory_length
        self.reid_memory_frames = reid_memory_frames
        self.reid_threshold = reid_threshold
        self.spawn_confidence = spawn_confidence

        self._next_id = 1
        self.tracks: dict[int, FaceTrack] = {}
        self._lost_gallery: dict[int, _LostGalleryEntry] = {}
        self.history_log: list[TrajectoryRecord] = []

    def toggle_tracker_type(self) -> TrackerType:
        """Toggle between KCF and CSRT and force re-initialization on next detection."""
        self.tracker_type = "csrt" if self.tracker_type == "kcf" else "kcf"
        return self.tracker_type

    def clear_trajectories(self) -> None:
        """Clear drawn trajectory trails while keeping active tracks."""
        for track in self.tracks.values():
            center = track.center
            track.trajectory.clear()
            track.trajectory.append(center)

    def reset(self) -> None:
        """Drop all active tracks and short-term Re-ID gallery."""
        self.tracks.clear()
        self._lost_gallery.clear()

    def _init_tracker(self, frame: np.ndarray, bbox: tuple[int, int, int, int]):
        tracker = create_cv_tracker(self.tracker_type)
        result = tracker.init(frame, bbox)
        if result is False:
            return None
        return tracker

    def _prune_gallery(self, frame_idx: int) -> None:
        for tid in list(self._lost_gallery.keys()):
            if frame_idx - self._lost_gallery[tid].lost_at_frame > self.reid_memory_frames:
                del self._lost_gallery[tid]

    def _archive_track(self, track: FaceTrack, frame_idx: int) -> None:
        if track.appearance is not None:
            self._lost_gallery[track.track_id] = _LostGalleryEntry(
                track_id=track.track_id,
                last_bbox=track.bbox,
                appearance=track.appearance,
                lost_at_frame=frame_idx,
                first_seen=track.first_seen,
                total_frames=track.total_frames,
                trajectory=track.trajectory,
            )

    def _try_reidentify(
        self,
        det: Detection,
        det_hist: np.ndarray | None,
        frame_shape: tuple[int, ...],
    ) -> _LostGalleryEntry | None:
        if det_hist is None or not self._lost_gallery:
            return None
        fh, fw = frame_shape[:2]
        frame_diag = max(1.0, (fw * fw + fh * fh) ** 0.5)
        best_entry: _LostGalleryEntry | None = None
        best_score = self.reid_threshold

        for entry in self._lost_gallery.values():
            app_sim = _compare_appearance(det_hist, entry.appearance)
            lx, ly, lw, lh = entry.last_bbox
            lcx, lcy = lx + lw // 2, ly + lh // 2
            dist = ((det.center[0] - lcx) ** 2 + (det.center[1] - lcy) ** 2) ** 0.5
            spatial_bonus = max(0.0, 1.0 - dist / (0.85 * frame_diag))
            combined = 0.72 * app_sim + 0.28 * spatial_bonus
            if combined >= best_score:
                best_score = combined
                best_entry = entry

        if best_entry is not None:
            del self._lost_gallery[best_entry.track_id]
        return best_entry

    def update_with_detections(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        frame_idx: int,
        record_history: bool = False,
    ) -> list[FaceTrack]:
        """Associate fresh detections with existing tracks, smooth via Kalman, and re-init trackers."""
        self._prune_gallery(frame_idx)

        # Advance existing trackers & Kalman predictions so boxes align with the current frame
        for tid in list(self.tracks.keys()):
            track = self.tracks[tid]
            predicted_raw = track.kalman.predict() if track.kalman is not None else None
            ok, raw_box = track.tracker.update(frame)
            if ok:
                sanitized = _sanitize_bbox(raw_box, frame.shape)
                if sanitized is not None:
                    track.bbox = sanitized
            elif predicted_raw is not None:
                pred_sanitized = _sanitize_bbox(predicted_raw, frame.shape)
                if pred_sanitized is not None:
                    track.bbox = pred_sanitized

        det_hists = [_compute_appearance_hist(frame, det.bbox) for det in detections]

        matched_track_ids: set[int] = set()
        matched_det_indices: set[int] = set()

        # Combined IoU + normalized centroid + appearance scoring
        pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for tid, track in self.tracks.items():
                iou = compute_iou(det.bbox, track.bbox)
                app_sim = _compare_appearance(det_hists[det_idx], track.appearance)
                if iou >= self.iou_threshold:
                    score = iou + 0.15 * app_sim
                    pairs.append((score, det_idx, tid))
                else:
                    dx = det.center[0] - track.center[0]
                    dy = det.center[1] - track.center[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    scale = max(det.w, det.h, track.bbox[2], track.bbox[3], 1)
                    if dist < 0.90 * scale:
                        spatial = 1.0 - dist / (0.90 * scale)
                        score = 0.22 * spatial + 0.12 * app_sim
                        pairs.append((score, det_idx, tid))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _score, det_idx, tid in pairs:
            if det_idx in matched_det_indices or tid in matched_track_ids:
                continue
            matched_det_indices.add(det_idx)
            matched_track_ids.add(tid)

            det = detections[det_idx]
            track = self.tracks[tid]

            # Smooth box through Kalman filter (blending fresh detection for zero drift + zero jitter)
            if track.kalman is None:
                track.kalman = _BBoxKalman(det.bbox)
                smoothed_bbox = det.bbox
            else:
                est = track.kalman.correct(det.bbox)
                smoothed = _sanitize_bbox(est, frame.shape)
                smoothed_bbox = smoothed if smoothed is not None else det.bbox

            new_tracker = self._init_tracker(frame, det.bbox)
            if new_tracker is not None:
                track.tracker = new_tracker

            track.bbox = smoothed_bbox
            track.confidence = det.confidence
            track.lost_frames = 0
            track.total_frames += 1
            track.source = "DETECT"
            track.landmarks = det.landmarks
            if det_hists[det_idx] is not None:
                if track.appearance is None:
                    track.appearance = det_hists[det_idx]
                else:
                    track.appearance = cv2.addWeighted(track.appearance, 0.80, det_hists[det_idx], 0.20, 0)
            track.trajectory.append(track.center)

        # Spawn new tracks (or recover from short-term Re-ID gallery) for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx in matched_det_indices:
                continue

            recovered = self._try_reidentify(det, det_hists[det_idx], frame.shape)
            # Confidence hysteresis: allow lower-confidence detections to recover an existing ID,
            # but require >= spawn_confidence to mint a brand-new Face ID
            if recovered is None and det.confidence < self.spawn_confidence:
                continue

            tracker = self._init_tracker(frame, det.bbox)
            if tracker is None:
                continue

            if recovered is not None:
                tid = recovered.track_id
                trail = recovered.trajectory
                trail.append(det.center)
                first_seen = recovered.first_seen
                total_frames = recovered.total_frames + 1
            else:
                tid = self._next_id
                self._next_id += 1
                trail = deque(maxlen=self.trajectory_length)
                trail.append(det.center)
                first_seen = time.perf_counter()
                total_frames = 1

            self.tracks[tid] = FaceTrack(
                track_id=tid,
                bbox=det.bbox,
                confidence=det.confidence,
                tracker=tracker,
                trajectory=trail,
                lost_frames=0,
                total_frames=total_frames,
                source="DETECT",
                landmarks=det.landmarks,
                first_seen=first_seen,
                appearance=det_hists[det_idx],
                kalman=_BBoxKalman(det.bbox),
            )
            matched_track_ids.add(tid)

        # Age unmatched tracks and archive pruned tracks to short-term Re-ID gallery
        for tid in list(self.tracks.keys()):
            if tid not in matched_track_ids:
                track = self.tracks[tid]
                track.lost_frames += 1
                if track.lost_frames > self.max_lost_frames:
                    self._archive_track(track, frame_idx)
                    del self.tracks[tid]

        active = list(self.tracks.values())
        if record_history:
            self._append_history(active, frame_idx)
        return active

    def update_trackers(
        self,
        frame: np.ndarray,
        frame_idx: int,
        record_history: bool = False,
    ) -> list[FaceTrack]:
        """Advance all active KCF/CSRT trackers on the current frame with Kalman smoothing."""
        for tid in list(self.tracks.keys()):
            track = self.tracks[tid]
            old_bbox = track.bbox
            if track.kalman is not None:
                track.kalman.predict()

            ok, raw_box = track.tracker.update(frame)
            sanitized = _sanitize_bbox(raw_box, frame.shape) if ok else None
            if sanitized is not None:
                if track.kalman is not None:
                    est = track.kalman.correct(sanitized)
                    smoothed = _sanitize_bbox(est, frame.shape)
                    new_bbox = smoothed if smoothed is not None else sanitized
                else:
                    new_bbox = sanitized

                track.bbox = new_bbox
                track.landmarks = _transform_landmarks(track.landmarks, old_bbox, new_bbox)
                track.lost_frames = 0
                track.total_frames += 1
                track.source = "TRACK"
                track.trajectory.append(track.center)
            else:
                track.lost_frames += 1
                if track.lost_frames > self.max_lost_frames:
                    self._archive_track(track, frame_idx)
                    del self.tracks[tid]

        active = list(self.tracks.values())
        if record_history:
            self._append_history(active, frame_idx)
        return active

    def _append_history(self, tracks: list[FaceTrack], frame_idx: int) -> None:
        for track in tracks:
            if track.lost_frames > 0:
                continue
            x, y, w, h = track.bbox
            cx, cy = track.center
            self.history_log.append(
                TrajectoryRecord(
                    frame_idx=frame_idx,
                    track_id=track.track_id,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    cx=cx,
                    cy=cy,
                    confidence=round(track.confidence, 4),
                    source=track.source,
                )
            )
