"""Phase 3 & 4: Lightweight CPU Tracking (KCF / CSRT) & Multi-Face Trajectory Management.

Implements a hybrid Detect-then-Track architecture:
- Periodically invokes the face detector (every ``detect_interval`` frames or when
  all tracks are lost) to discover new faces and correct tracker drift.
- Tracks each face frame-by-frame with OpenCV's lightweight CPU correlation-filter
  trackers (``kcf`` for maximum FPS or ``csrt`` for higher robustness to scale and
  occlusion).
- Associates detections to existing tracks via IoU + normalized centroid distance
  so every face keeps a stable ID and continuous trajectory history.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from src.detector import Detection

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

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bbox
        return (x + w // 2, y + h // 2)

    @property
    def velocity(self) -> tuple[float, float]:
        """Smoothed recent displacement vector ``(dx, dy)`` in pixels per frame."""
        if len(self.trajectory) < 2:
            return (0.0, 0.0)
        window = min(5, len(self.trajectory) - 1)
        x_old, y_old = self.trajectory[-1 - window]
        x_now, y_now = self.trajectory[-1]
        return ((x_now - x_old) / window, (y_now - y_old) / window)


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
    """Coordinates periodic detection with continuous KCF/CSRT multi-face tracking."""

    def __init__(
        self,
        tracker_type: TrackerType = "kcf",
        iou_threshold: float = 0.25,
        max_lost_frames: int = 12,
        trajectory_length: int = 64,
    ) -> None:
        if tracker_type not in ("kcf", "csrt"):
            raise ValueError(f"Unsupported tracker_type '{tracker_type}'. Use 'kcf' or 'csrt'.")
        self.tracker_type: TrackerType = tracker_type
        self.iou_threshold = iou_threshold
        self.max_lost_frames = max_lost_frames
        self.trajectory_length = trajectory_length

        self._next_id = 1
        self.tracks: dict[int, FaceTrack] = {}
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
        """Drop all active tracks."""
        self.tracks.clear()

    def _init_tracker(self, frame: np.ndarray, bbox: tuple[int, int, int, int]):
        tracker = create_cv_tracker(self.tracker_type)
        result = tracker.init(frame, bbox)
        if result is False:
            return None
        return tracker

    def update_with_detections(
        self,
        frame: np.ndarray,
        detections: list[Detection],
        frame_idx: int,
        record_history: bool = False,
    ) -> list[FaceTrack]:
        """Associate fresh detections with existing tracks and re-initialize trackers."""
        # First advance existing trackers by one frame so their predicted boxes align
        # with the current frame before matching against detections.
        for tid in list(self.tracks.keys()):
            track = self.tracks[tid]
            ok, raw_box = track.tracker.update(frame)
            if ok:
                sanitized = _sanitize_bbox(raw_box, frame.shape)
                if sanitized is not None:
                    track.bbox = sanitized

        matched_track_ids: set[int] = set()
        matched_det_indices: set[int] = set()

        # Greedy best-match by IoU (with centroid-distance fallback for fast motion)
        pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            for tid, track in self.tracks.items():
                iou = compute_iou(det.bbox, track.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, det_idx, tid))
                else:
                    dx = det.center[0] - track.center[0]
                    dy = det.center[1] - track.center[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    scale = max(det.w, det.h, track.bbox[2], track.bbox[3], 1)
                    if dist < 0.75 * scale:
                        score = 0.2 * (1.0 - dist / (0.75 * scale))
                        pairs.append((score, det_idx, tid))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _score, det_idx, tid in pairs:
            if det_idx in matched_det_indices or tid in matched_track_ids:
                continue
            matched_det_indices.add(det_idx)
            matched_track_ids.add(tid)

            det = detections[det_idx]
            track = self.tracks[tid]
            new_tracker = self._init_tracker(frame, det.bbox)
            if new_tracker is not None:
                track.tracker = new_tracker
            track.bbox = det.bbox
            track.confidence = det.confidence
            track.lost_frames = 0
            track.total_frames += 1
            track.source = "DETECT"
            track.trajectory.append(track.center)

        # Spawn new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx in matched_det_indices:
                continue
            tracker = self._init_tracker(frame, det.bbox)
            if tracker is None:
                continue
            tid = self._next_id
            self._next_id += 1
            trail: deque[tuple[int, int]] = deque(maxlen=self.trajectory_length)
            trail.append(det.center)
            self.tracks[tid] = FaceTrack(
                track_id=tid,
                bbox=det.bbox,
                confidence=det.confidence,
                tracker=tracker,
                trajectory=trail,
                lost_frames=0,
                total_frames=1,
                source="DETECT",
            )
            matched_track_ids.add(tid)

        # Age unmatched tracks and prune stale ones
        for tid in list(self.tracks.keys()):
            if tid not in matched_track_ids:
                self.tracks[tid].lost_frames += 1
                if self.tracks[tid].lost_frames > self.max_lost_frames:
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
        """Advance all active KCF/CSRT trackers on the current frame (no detector run)."""
        for tid in list(self.tracks.keys()):
            track = self.tracks[tid]
            ok, raw_box = track.tracker.update(frame)
            sanitized = _sanitize_bbox(raw_box, frame.shape) if ok else None
            if sanitized is not None:
                track.bbox = sanitized
                track.lost_frames = 0
                track.total_frames += 1
                track.source = "TRACK"
                track.trajectory.append(track.center)
            else:
                track.lost_frames += 1
                if track.lost_frames > self.max_lost_frames:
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
