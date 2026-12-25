"""Studio-Grade Real-Time HUD, Facial Landmark, Privacy Blur & Trajectory Overlay."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import cv2
import numpy as np

from src.tracker import FaceTrack

# Vibrant, refined BGR palette for distinct Face IDs
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (135, 232, 95),   # Emerald Mint
    (255, 200, 75),   # Electric Cyan
    (95, 165, 255),   # Warm Coral-Amber
    (240, 130, 255),  # Orchid Magenta
    (110, 235, 255),  # Solar Gold
    (255, 150, 135),  # Soft Periwinkle
)


def color_for_id(track_id: int) -> tuple[int, int, int]:
    return _PALETTE[(track_id - 1) % len(_PALETTE)]


@lru_cache(maxsize=64)
def _cached_rounded_mask(w: int, h: int, radius: int) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Return cached (float32 3-ch mask, uint8 mask, border contours) for fast panel rendering."""
    mask = np.zeros((h, w), dtype=np.uint8)
    r = max(0, min(radius, w // 2, h // 2))
    if r == 0:
        mask[:, :] = 255
    else:
        cv2.rectangle(mask, (r, 0), (w - r, h), 255, -1)
        cv2.rectangle(mask, (0, r), (w, h - r), 255, -1)
        cv2.circle(mask, (r, r), r, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, (w - r - 1, r), r, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, (r, h - r - 1), r, 255, -1, cv2.LINE_AA)
        cv2.circle(mask, (w - r - 1, h - r - 1), r, 255, -1, cv2.LINE_AA)

    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return mask_f, mask, tuple(contours)


def _draw_frosted_panel(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    radius: int = 12,
    tint: tuple[int, int, int] = (16, 19, 26),
    alpha: float = 0.72,
    border_color: tuple[int, int, int] | None = (88, 98, 120),
    fast_blur: bool = True,
) -> None:
    """Render an Apple-style frosted-glass rounded panel onto ``frame`` in place (~0.2ms)."""
    fh, fw = frame.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(fw, x + w)
    y2 = min(fh, y + h)
    pw, ph = x2 - x1, y2 - y1
    if pw <= 4 or ph <= 4:
        return

    roi = frame[y1:y2, x1:x2]
    if fast_blur and pw >= 16 and ph >= 16:
        small = cv2.resize(roi, (max(4, pw // 4), max(4, ph // 4)), interpolation=cv2.INTER_LINEAR)
        small = cv2.GaussianBlur(small, (5, 5), 0)
        blurred = cv2.resize(small, (pw, ph), interpolation=cv2.INTER_LINEAR)
    else:
        blurred = roi

    tint_layer = np.empty_like(roi)
    tint_layer[:, :] = tint
    blended = cv2.addWeighted(tint_layer, alpha, blurred, 1.0 - alpha, 0)

    mask_f, _mask_u8, contours = _cached_rounded_mask(pw, ph, radius)
    composed = (blended.astype(np.float32) * mask_f + roi.astype(np.float32) * (1.0 - mask_f)).astype(np.uint8)
    frame[y1:y2, x1:x2] = composed

    if border_color is not None and contours:
        shifted = [c + np.array([[[x1, y1]]]) for c in contours]
        cv2.drawContours(frame, shifted, -1, border_color, 1, cv2.LINE_AA)


def _draw_text(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    font: int = cv2.FONT_HERSHEY_DUPLEX,
    scale: float = 0.55,
    color: tuple[int, int, int] = (242, 246, 252),
    thickness: int = 1,
    shadow: bool = True,
) -> None:
    if shadow:
        cv2.putText(
            frame,
            text,
            (org[0] + 1, org[1] + 1),
            font,
            scale,
            (8, 10, 14),
            thickness + 1,
            cv2.LINE_AA,
        )
    cv2.putText(frame, text, org, font, scale, color, thickness, cv2.LINE_AA)


def _apply_privacy_blur(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
    """Anonymize a detected face region using a soft elliptical Gaussian blur."""
    fh, fw = frame.shape[:2]
    x, y, w, h = bbox
    pad_x = int(w * 0.08)
    pad_y = int(h * 0.08)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(fw, x + w + pad_x)
    y2 = min(fh, y + h + pad_y)
    rw, rh = x2 - x1, y2 - y1
    if rw < 8 or rh < 8:
        return

    roi = frame[y1:y2, x1:x2]
    # Fast pixel-preserving strong blur via downscale + blur + upscale
    small = cv2.resize(roi, (max(4, rw // 10), max(4, rh // 10)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    blurred = cv2.resize(small, (rw, rh), interpolation=cv2.INTER_LINEAR)

    mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.ellipse(mask, (rw // 2, rh // 2), (max(1, rw // 2), max(1, rh // 2)), 0, 0, 360, 255, -1, cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    mask_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    frame[y1:y2, x1:x2] = (blurred.astype(np.float32) * mask_f + roi.astype(np.float32) * (1.0 - mask_f)).astype(np.uint8)


def _draw_corner_box(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    fh, fw = frame.shape[:2]
    x, y, w, h = bbox
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(fw - 1, x + w), min(fh - 1, y + h)
    if x2 <= x1 or y2 <= y1:
        return

    # Subtle translucent interior tint
    roi = frame[y1:y2, x1:x2]
    tint = np.empty_like(roi)
    tint[:, :] = color
    frame[y1:y2, x1:x2] = cv2.addWeighted(tint, 0.05, roi, 0.95, 0)

    # Fine outer hairline frame
    dim_color = tuple(int(c * 0.48) for c in color)
    cv2.rectangle(frame, (x1, y1), (x2, y2), dim_color, 1, cv2.LINE_AA)

    # Crisp corner brackets
    corner = max(14, min(x2 - x1, y2 - y1) // 4)
    t = max(2, thickness + 1)
    cv2.line(frame, (x1, y1), (x1 + corner, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - corner, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + corner, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - corner, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner), color, t, cv2.LINE_AA)


def _draw_landmarks(
    frame: np.ndarray,
    landmarks: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    ui_scale: float,
) -> None:
    """Draw 5-point facial landmarks (eyes, nose, mouth corners) with subtle geometry lines."""
    if len(landmarks) < 5:
        return
    r_eye, l_eye, nose, r_mouth, l_mouth = landmarks[:5]
    line_color = tuple(int(c * 0.72) for c in color)
    cv2.line(frame, r_eye, l_eye, line_color, 1, cv2.LINE_AA)
    eye_mid = ((r_eye[0] + l_eye[0]) // 2, (r_eye[1] + l_eye[1]) // 2)
    cv2.line(frame, eye_mid, nose, line_color, 1, cv2.LINE_AA)
    cv2.line(frame, r_mouth, l_mouth, line_color, 1, cv2.LINE_AA)

    pt_r = max(2, int(round(3.2 * ui_scale)))
    for pt in (r_eye, l_eye, nose, r_mouth, l_mouth):
        cv2.circle(frame, pt, pt_r + 2, (16, 18, 24), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, pt_r, (245, 250, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, pt_r, color, 1, cv2.LINE_AA)


def _scale_bbox(bbox: tuple[int, int, int, int], sx: float, sy: float) -> tuple[int, int, int, int]:
    if sx == 1.0 and sy == 1.0:
        return bbox
    x, y, w, h = bbox
    return (int(round(x * sx)), int(round(y * sy)), int(round(w * sx)), int(round(h * sy)))


def _scale_pt(pt: tuple[int, int], sx: float, sy: float) -> tuple[int, int]:
    if sx == 1.0 and sy == 1.0:
        return pt
    return (int(round(pt[0] * sx)), int(round(pt[1] * sy)))


def draw_tracks(
    frame: np.ndarray,
    tracks: list[FaceTrack],
    *,
    coord_scale: tuple[float, float] = (1.0, 1.0),
    show_landmarks: bool = True,
    privacy_blur: bool = False,
    show_trails: bool = True,
) -> np.ndarray:
    """Draw bounding boxes, Face ID pills, landmarks, optional privacy blur, and trajectory trails."""
    canvas = frame.copy()
    fh, fw = canvas.shape[:2]
    sx, sy = coord_scale
    ui_scale = max(0.70, min(1.35, fw / 1280.0))

    for track in tracks:
        if track.lost_frames > 0:
            continue
        color = color_for_id(track.track_id)
        bbox = _scale_bbox(track.bbox, sx, sy)

        if privacy_blur:
            _apply_privacy_blur(canvas, bbox)

        _draw_corner_box(canvas, bbox, color, thickness=max(2, int(round(2 * ui_scale))))

        # 5-point facial landmarks (YuNet)
        if show_landmarks and not privacy_blur and track.landmarks is not None:
            scaled_lm = [_scale_pt(pt, sx, sy) for pt in track.landmarks]
            _draw_landmarks(canvas, scaled_lm, color, ui_scale)

        # Smooth fading trajectory trail
        if show_trails:
            points = [_scale_pt(pt, sx, sy) for pt in track.trajectory]
            total = len(points)
            if total >= 2:
                for i in range(1, total):
                    ratio = i / float(total)
                    thickness = max(1, int(round((1.2 + 3.0 * ratio) * ui_scale)))
                    faded = tuple(int(c * (0.28 + 0.72 * ratio)) for c in color)
                    cv2.line(canvas, points[i - 1], points[i], faded, thickness, cv2.LINE_AA)

            # Center marker + motion vector arrow
            cx, cy = _scale_pt(track.center, sx, sy)
            dot_r = max(3, int(round(4.0 * ui_scale)))
            cv2.circle(canvas, (cx, cy), dot_r + 2, (16, 18, 24), -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), dot_r, color, -1, cv2.LINE_AA)

            vx, vy = track.velocity
            vx_s, vy_s = vx * sx, vy * sy
            speed = (vx_s * vx_s + vy_s * vy_s) ** 0.5
            if speed > 1.5:
                tip = (int(cx + vx_s * 4), int(cy + vy_s * 4))
                cv2.arrowedLine(
                    canvas,
                    (cx, cy),
                    tip,
                    (245, 248, 255),
                    max(1, int(round(2 * ui_scale))),
                    cv2.LINE_AA,
                    tipLength=0.35,
                )

        # Floating frosted pill badge with confidence bar
        x, y, _w, _h = bbox
        parts = [f"ID #{track.track_id}", track.source]
        if track.confidence < 0.999:
            parts.append(f"{track.confidence * 100:.0f}%")
        if track.dwell_seconds >= 1.0:
            parts.append(f"{track.dwell_seconds:.0f}s")
        label = "  |  ".join(parts)

        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.50 * ui_scale
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
        pad_x = int(round(12 * ui_scale))
        pad_y = int(round(7 * ui_scale))
        dot_space = int(round(14 * ui_scale))
        pill_w = tw + pad_x * 2 + dot_space
        pill_h = th + pad_y * 2 + 3
        pill_x = max(6, min(x, fw - pill_w - 6))
        pill_y = max(6, y - pill_h - 8)

        _draw_frosted_panel(
            canvas,
            pill_x,
            pill_y,
            pill_w,
            pill_h,
            radius=max(6, int(round(9 * ui_scale))),
            tint=(16, 20, 28),
            alpha=0.80,
            border_color=color,
        )
        # Colored accent indicator dot
        cv2.circle(
            canvas,
            (pill_x + pad_x + 3, pill_y + pill_h // 2 - 1),
            max(3, int(round(3.8 * ui_scale))),
            color,
            -1,
            cv2.LINE_AA,
        )
        _draw_text(
            canvas,
            label,
            (pill_x + pad_x + dot_space, pill_y + pad_y + th - 1),
            font=font,
            scale=font_scale,
            color=(245, 248, 252),
            thickness=1,
            shadow=False,
        )
        # Thin confidence meter bar along pill bottom
        bar_pad = int(round(8 * ui_scale))
        bar_w = max(4, int(round((pill_w - bar_pad * 2) * max(0.0, min(1.0, track.confidence)))))
        bar_y = pill_y + pill_h - 3
        cv2.line(canvas, (pill_x + bar_pad, bar_y), (pill_x + bar_pad + bar_w, bar_y), color, 2, cv2.LINE_AA)

    return canvas


def _draw_sparkline(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    values: Sequence[float],
    color: tuple[int, int, int],
) -> None:
    """Draw a clean miniature FPS sparkline chart inside the HUD."""
    if len(values) < 2 or w < 20 or h < 12:
        return
    # Subtle chart frame & 30 FPS guideline
    cv2.rectangle(frame, (x, y), (x + w, y + h), (48, 56, 72), 1)
    max_v = max(60.0, max(values) * 1.15)
    ref_y = y + h - int(round((30.0 / max_v) * (h - 4))) - 2
    if y < ref_y < y + h:
        cv2.line(frame, (x + 1, ref_y), (x + w - 1, ref_y), (58, 66, 82), 1, cv2.LINE_AA)

    pts: list[tuple[int, int]] = []
    n = len(values)
    for i, val in enumerate(values):
        px = x + 2 + int(round((i / float(max(1, n - 1))) * (w - 4)))
        clamped = max(0.0, min(max_v, val))
        py = y + h - 2 - int(round((clamped / max_v) * (h - 4)))
        pts.append((px, py))

    arr = np.array(pts, dtype=np.int32)
    cv2.polylines(frame, [arr], isClosed=False, color=color, thickness=1, lineType=cv2.LINE_AA)
    cv2.circle(frame, pts[-1], 2, color, -1, cv2.LINE_AA)


def _draw_face_inspector(
    out: np.ndarray,
    clean_frame: np.ndarray,
    tracks: Sequence[FaceTrack],
    *,
    coord_scale: tuple[float, float],
    ui_scale: float,
    margin: int,
    privacy_blur: bool,
) -> None:
    """Render a sleek top-right face analytics strip with live face thumbnails."""
    active = [t for t in tracks if t.lost_frames == 0][:3]
    if not active:
        return

    h, w = out.shape[:2]
    sx, sy = coord_scale
    card_w = int(round(235 * ui_scale))
    card_h = int(round(68 * ui_scale))
    gap = int(round(10 * ui_scale))
    thumb_size = int(round(48 * ui_scale))
    font = cv2.FONT_HERSHEY_DUPLEX

    start_x = w - margin - card_w
    if start_x < int(w * 0.55):
        return

    for idx, track in enumerate(active):
        cy = margin + idx * (card_h + gap)
        if cy + card_h > h - margin * 3:
            break
        color = color_for_id(track.track_id)
        _draw_frosted_panel(
            out,
            start_x,
            cy,
            card_w,
            card_h,
            radius=int(round(12 * ui_scale)),
            tint=(16, 19, 26),
            alpha=0.74,
            border_color=color,
        )

        # Live face crop thumbnail
        bx, by, bw, bh = _scale_bbox(track.bbox, sx, sy)
        fh, fw = clean_frame.shape[:2]
        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(fw, bx + bw), min(fh, by + bh)
        tx = start_x + int(round(10 * ui_scale))
        ty = cy + (card_h - thumb_size) // 2
        if x2 - x1 >= 8 and y2 - y1 >= 8:
            crop = clean_frame[y1:y2, x1:x2]
            if privacy_blur:
                crop = cv2.GaussianBlur(crop, (15, 15), 0)
            thumb = cv2.resize(crop, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
            mask_f, _, contours = _cached_rounded_mask(thumb_size, thumb_size, max(6, thumb_size // 5))
            roi = out[ty : ty + thumb_size, tx : tx + thumb_size]
            out[ty : ty + thumb_size, tx : tx + thumb_size] = (
                thumb.astype(np.float32) * mask_f + roi.astype(np.float32) * (1.0 - mask_f)
            ).astype(np.uint8)
            if contours:
                shifted = [c + np.array([[[tx, ty]]]) for c in contours]
                cv2.drawContours(out, shifted, -1, color, 1, cv2.LINE_AA)

        info_x = tx + thumb_size + int(round(12 * ui_scale))
        roll = track.roll_degrees
        roll_txt = f"  {roll:+.0f}deg" if roll is not None else ""
        _draw_text(
            out,
            f"Face #{track.track_id}  {track.confidence * 100:.0f}%",
            (info_x, cy + int(round(26 * ui_scale))),
            font=font,
            scale=0.47 * ui_scale,
            color=(244, 248, 254),
        )
        vx, vy = track.velocity
        speed = ((vx * sx) ** 2 + (vy * sy) ** 2) ** 0.5
        _draw_text(
            out,
            f"{track.dwell_seconds:4.1f}s  {speed:3.0f}px/f{roll_txt}",
            (info_x, cy + int(round(50 * ui_scale))),
            font=font,
            scale=0.40 * ui_scale,
            color=(188, 198, 216),
        )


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
    fps_history: Sequence[float] | None = None,
    unique_faces: int | None = None,
    camera_label: str | None = None,
    is_recording: bool = False,
    recording_seconds: float = 0.0,
    split_view: bool = False,
    toast_text: str | None = None,
    tracks: Sequence[FaceTrack] | None = None,
    clean_frame: np.ndarray | None = None,
    coord_scale: tuple[float, float] = (1.0, 1.0),
    show_inspector: bool = True,
    privacy_blur: bool = False,
) -> np.ndarray:
    """Render a studio-grade frosted telemetry HUD, sparkline, face inspector, and shortcut bar."""
    out = frame.copy()
    h, w = out.shape[:2]
    ui_scale = max(0.65, min(1.25, w / 1280.0))
    margin = max(8, int(round(16 * ui_scale)))
    font = cv2.FONT_HERSHEY_DUPLEX

    # Compact layout for small frames (e.g. unit tests at 320x240)
    if w < 560:
        panel_w = min(w - margin * 2, 300)
        panel_h = min(h - margin * 2, 84)
        _draw_frosted_panel(out, margin, margin, panel_w, panel_h, radius=8, alpha=0.74, fast_blur=False)
        _draw_text(
            out,
            f"FPS {fps:4.1f} | Faces {active_faces} | #{frame_idx}",
            (margin + 10, margin + 24),
            font=font,
            scale=0.42,
            color=(135, 238, 150),
        )
        _draw_text(
            out,
            f"{detector_label}",
            (margin + 10, margin + 48),
            font=font,
            scale=0.38,
            color=(232, 236, 244),
        )
        _draw_text(
            out,
            f"{tracker_type.upper()} | {preprocess_mode.upper()}",
            (margin + 10, margin + 70),
            font=font,
            scale=0.38,
            color=(190, 200, 215),
        )
        return out

    # Split-view header tags
    if split_view:
        mid = w // 2
        tag_h = int(round(28 * ui_scale))
        left_w = int(round(92 * ui_scale))
        right_w = int(round(135 * ui_scale))
        _draw_frosted_panel(out, mid - left_w - 12, margin, left_w, tag_h, radius=tag_h // 2, alpha=0.74)
        _draw_text(out, "RAW", (mid - left_w + 14, margin + int(round(19 * ui_scale))), font=font, scale=0.45 * ui_scale)
        _draw_frosted_panel(out, mid + 12, margin, right_w, tag_h, radius=tag_h // 2, alpha=0.74, border_color=(135, 232, 95))
        _draw_text(
            out,
            preprocess_mode.upper(),
            (mid + 26, margin + int(round(19 * ui_scale))),
            font=font,
            scale=0.45 * ui_scale,
            color=(135, 238, 150),
        )

    # Top-left frosted telemetry card
    panel_w = min(int(round(430 * ui_scale)), w - margin * 2)
    panel_h = int(round(126 * ui_scale))
    _draw_frosted_panel(
        out,
        margin,
        margin,
        panel_w,
        panel_h,
        radius=int(round(14 * ui_scale)),
        tint=(14, 17, 24),
        alpha=0.74,
        border_color=(82, 94, 118),
    )

    fps_color = (120, 238, 140) if fps >= 24.0 else ((100, 205, 255) if fps >= 14.0 else (95, 110, 255))
    dot_color = (120, 238, 140) if active_faces > 0 else (255, 200, 75)
    cv2.circle(
        out,
        (margin + int(round(20 * ui_scale)), margin + int(round(27 * ui_scale))),
        max(4, int(round(5 * ui_scale))),
        dot_color,
        -1,
        cv2.LINE_AA,
    )

    uniq_txt = f"  ({unique_faces} total)" if unique_faces is not None else ""
    _draw_text(
        out,
        f"{fps:4.1f} FPS",
        (margin + int(round(36 * ui_scale)), margin + int(round(34 * ui_scale))),
        font=font,
        scale=0.68 * ui_scale,
        color=fps_color,
        thickness=1,
    )
    _draw_text(
        out,
        f"{active_faces} face{'s' if active_faces != 1 else ''}{uniq_txt}",
        (margin + int(round(156 * ui_scale)), margin + int(round(33 * ui_scale))),
        font=font,
        scale=0.50 * ui_scale,
        color=(236, 242, 248),
    )

    # Mini FPS Sparkline in top-right of telemetry card
    if fps_history and len(fps_history) >= 2:
        sp_w = int(round(108 * ui_scale))
        sp_h = int(round(32 * ui_scale))
        _draw_sparkline(
            out,
            margin + panel_w - sp_w - int(round(14 * ui_scale)),
            margin + int(round(12 * ui_scale)),
            sp_w,
            sp_h,
            fps_history,
            fps_color,
        )

    # Subtle separator rule
    sep_y = margin + int(round(52 * ui_scale))
    cv2.line(
        out,
        (margin + int(round(14 * ui_scale)), sep_y),
        (margin + panel_w - int(round(14 * ui_scale)), sep_y),
        (52, 60, 78),
        1,
    )

    meta_x = margin + int(round(16 * ui_scale))
    _draw_text(
        out,
        f"DET  {detector_label}",
        (meta_x, margin + int(round(78 * ui_scale))),
        font=font,
        scale=0.47 * ui_scale,
        color=(232, 238, 246),
    )
    cam_part = f"   |   {camera_label}" if camera_label else ""
    _draw_text(
        out,
        f"TRK  {tracker_type.upper()}   |   EQ  {preprocess_mode.upper()}{cam_part}",
        (meta_x, margin + int(round(106 * ui_scale))),
        font=font,
        scale=0.45 * ui_scale,
        color=(186, 198, 218),
    )

    # Top-center REC badge
    if is_recording:
        mins, secs = divmod(int(recording_seconds), 60)
        rec_txt = f"REC  {mins:02d}:{secs:02d}"
        r_scale = 0.50 * ui_scale
        (rw, rh), _ = cv2.getTextSize(rec_txt, font, r_scale, 1)
        pill_w = rw + int(round(42 * ui_scale))
        pill_h = rh + int(round(16 * ui_scale))
        pill_x = (w - pill_w) // 2
        _draw_frosted_panel(
            out,
            pill_x,
            margin,
            pill_w,
            pill_h,
            radius=pill_h // 2,
            tint=(30, 14, 18),
            alpha=0.82,
            border_color=(85, 85, 245),
        )
        pulse = (frame_idx // 12) % 2 == 0
        if pulse:
            cv2.circle(
                out,
                (pill_x + int(round(18 * ui_scale)), margin + pill_h // 2),
                max(4, int(round(4.5 * ui_scale))),
                (70, 75, 255),
                -1,
                cv2.LINE_AA,
            )
        _draw_text(
            out,
            rec_txt,
            (pill_x + int(round(30 * ui_scale)), margin + pill_h - int(round(8 * ui_scale))),
            font=font,
            scale=r_scale,
            color=(248, 245, 248),
        )

    # Top-right live face inspector strip
    if show_inspector and tracks and clean_frame is not None:
        _draw_face_inspector(
            out,
            clean_frame,
            tracks,
            coord_scale=coord_scale,
            ui_scale=ui_scale,
            margin=margin,
            privacy_blur=privacy_blur,
        )

    # Centered toast notification pill
    if toast_text:
        t_scale = 0.50 * ui_scale
        (tw, th), _ = cv2.getTextSize(toast_text, font, t_scale, 1)
        t_pad_x = int(round(20 * ui_scale))
        t_pad_y = int(round(10 * ui_scale))
        t_w = min(tw + t_pad_x * 2, w - margin * 2)
        t_h = th + t_pad_y * 2
        t_x = (w - t_w) // 2
        t_y = h - margin - (int(round(56 * ui_scale)) if show_controls else 0) - t_h - int(round(8 * ui_scale))
        _draw_frosted_panel(
            out,
            t_x,
            t_y,
            t_w,
            t_h,
            radius=t_h // 2,
            tint=(18, 24, 34),
            alpha=0.82,
            border_color=(125, 225, 145),
        )
        _draw_text(
            out,
            toast_text,
            (t_x + (t_w - tw) // 2, t_y + t_pad_y + th - 1),
            font=font,
            scale=t_scale,
            color=(242, 248, 252),
        )

    # Clean floating bottom shortcut bar
    if show_controls and h >= 360:
        controls = (
            "[E] Eq  [D] Det  [T] Trk  [V] Cam  [L] Landmarks  [P] Blur  "
            "[B] Split  [W] Rec  [I] Cards  [H] HUD  [S] Snap  [Q] Quit"
        )
        c_scale = 0.42 * ui_scale
        (cw, ch), _ = cv2.getTextSize(controls, font, c_scale, 1)
        bar_pad_x = int(round(18 * ui_scale))
        bar_pad_y = int(round(10 * ui_scale))
        bar_w = min(cw + bar_pad_x * 2, w - margin * 2)
        bar_h = ch + bar_pad_y * 2
        bar_x = (w - bar_w) // 2
        bar_y = h - bar_h - margin

        _draw_frosted_panel(
            out,
            bar_x,
            bar_y,
            bar_w,
            bar_h,
            radius=bar_h // 2,
            tint=(14, 17, 24),
            alpha=0.72,
            border_color=(76, 86, 108),
        )
        _draw_text(
            out,
            controls,
            (bar_x + (bar_w - cw) // 2, bar_y + bar_pad_y + ch - 1),
            font=font,
            scale=c_scale,
            color=(208, 216, 230),
        )

    return out
