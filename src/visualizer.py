"""Real-time HUD and Trajectory Visualization Overlay."""

from __future__ import annotations

import cv2
import numpy as np

from src.tracker import FaceTrack

# Vibrant, high-contrast BGR palette for distinct Face IDs
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (80, 220, 100),   # Emerald
    (255, 190, 50),   # Cyan-Blue
    (70, 140, 255),   # Orange
    (220, 100, 255),  # Magenta
    (90, 230, 255),   # Yellow
    (255, 120, 120),  # Cornflower
)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[(track_id - 1) % len(_PALETTE)]


def _draw_corner_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x, y, w, h = bbox
    x2, y2 = x + w, y + h
    cv2.rectangle(frame, (x, y), (x2, y2), color, 1, cv2.LINE_AA)

    corner = max(10, min(w, h) // 5)
    t = thickness + 1
    # Top-left
    cv2.line(frame, (x, y), (x + corner, y), color, t, cv2.LINE_AA)
    cv2.line(frame, (x, y), (x, y + corner), color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(frame, (x2, y), (x2 - corner, y), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y), (x2, y + corner), color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(frame, (x, y2), (x + corner, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x, y2), (x, y2 - corner), color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color, t, cv2.LINE_AA)


def draw_tracks(frame: np.ndarray, tracks: list[FaceTrack]) -> np.ndarray:
    """Draw bounding boxes, Face ID labels, and smooth trajectory trails onto ``frame``."""
    canvas = frame.copy()

    for track in tracks:
        if track.lost_frames > 0:
            continue
        color = color_for_id(track.track_id)
        _draw_corner_box(canvas, track.bbox, color, thickness=2)

        # Draw fading trajectory trail
        points = list(track.trajectory)
        total = len(points)
        if total >= 2:
            for i in range(1, total):
                ratio = i / float(total)
                thickness = max(1, int(round(1 + 2.5 * ratio)))
                faded = tuple(int(c * (0.35 + 0.65 * ratio)) for c in color)
                cv2.line(canvas, points[i - 1], points[i], faded, thickness, cv2.LINE_AA)

        # Draw current center dot and predicted short motion arrow
        cx, cy = track.center
        cv2.circle(canvas, (cx, cy), 4, color, -1, cv2.LINE_AA)
        vx, vy = track.velocity
        speed = (vx * vx + vy * vy) ** 0.5
        if speed > 1.2:
            tip = (int(cx + vx * 4), int(cy + vy * 4))
            cv2.arrowedLine(canvas, (cx, cy), tip, (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

        # Label badge above bounding box
        x, y, _w, _h = track.bbox
        label = f"ID #{track.track_id} | {track.source}"
        if track.confidence < 0.999:
            label += f" {track.confidence * 100:.0f}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.52
        (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
        label_y = max(th + 8, y - 6)
        cv2.rectangle(
            canvas,
            (x, label_y - th - 6),
            (x + tw + 10, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x + 5, label_y - 2),
            font,
            scale,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    return canvas


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    detector_label: str,
    tracker_type: str,
    preprocess_mode: str,
    active_faces: int,
    frame_idx: int,
    show_controls: bool = True,
) -> np.ndarray:
    """Render a clean semi-transparent telemetry HUD on the top-left of ``frame``."""
    h, w = frame.shape[:2]
    panel_w = min(380, w - 20)
    panel_h = 128 if show_controls else 104

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (80, 90, 110), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        (f"FPS: {fps:5.1f}  |  Faces: {active_faces}  |  Frame: {frame_idx}", (80, 235, 130), 0.54, 2),
        (f"Detector: {detector_label}", (235, 235, 240), 0.48, 1),
        (f"Tracker:  {tracker_type.upper()}  |  Preproc: {preprocess_mode.upper()}", (235, 235, 240), 0.48, 1),
    ]
    if show_controls:
        lines.append(
            ("[e] Eq  [d] Det  [t] Trk  [c] Clear  [s] Snap  [q] Quit", (175, 185, 205), 0.40, 1)
        )

    y_cursor = 34
    for text, color, scale, thick in lines:
        cv2.putText(frame, text, (22, y_cursor), font, scale, color, thick, cv2.LINE_AA)
        y_cursor += 25

    return frame
