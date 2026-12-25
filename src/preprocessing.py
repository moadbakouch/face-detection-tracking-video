"""Phase 1: Frame Preprocessing — Histogram Equalization for Lighting Standardization.

Supports three modes:
- ``clahe``: Contrast Limited Adaptive Histogram Equalization on the Y (luminance)
  channel of YCrCb. Preserves natural skin tones while normalizing harsh shadows
  and uneven illumination without over-amplifying sensor noise.
- ``global``: Classic global histogram equalization on the Y channel of YCrCb.
- ``none``: Pass-through without illumination normalization.
"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

PreprocessMode = Literal["clahe", "global", "none"]
PREPROCESS_MODES: tuple[PreprocessMode, ...] = ("clahe", "global", "none")


class FramePreprocessor:
    """Standardizes per-frame lighting using luminance-channel histogram equalization."""

    def __init__(
        self,
        mode: PreprocessMode = "clahe",
        clip_limit: float = 1.6,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> None:
        if mode not in PREPROCESS_MODES:
            raise ValueError(f"Unsupported preprocessing mode '{mode}'. Choose from {PREPROCESS_MODES}.")
        self.mode: PreprocessMode = mode
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self._clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def cycle_mode(self) -> PreprocessMode:
        """Cycle to the next preprocessing mode (useful for live demos)."""
        idx = (PREPROCESS_MODES.index(self.mode) + 1) % len(PREPROCESS_MODES)
        self.mode = PREPROCESS_MODES[idx]
        return self.mode

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Return a lighting-standardized copy of ``frame`` (BGR uint8)."""
        if self.mode == "none":
            return frame

        if frame.ndim == 2:
            if self.mode == "clahe":
                return self._clahe.apply(frame)
            return cv2.equalizeHist(frame)

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y_channel, cr, cb = cv2.split(ycrcb)

        if self.mode == "clahe":
            y_eq = self._clahe.apply(y_channel)
        else:
            y_eq = cv2.equalizeHist(y_channel)

        merged = cv2.merge((y_eq, cr, cb))
        return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    def apply_split_comparison(self, raw_frame: np.ndarray, processed_frame: np.ndarray) -> np.ndarray:
        """Compose a left/right split-screen view (Raw vs Preprocessed) for live demos."""
        h, w = raw_frame.shape[:2]
        mid = w // 2
        composed = raw_frame.copy()
        composed[:, mid:] = processed_frame[:, mid:]

        # Crisp vertical divider line
        cv2.line(composed, (mid, 0), (mid, h), (230, 236, 246), 2, cv2.LINE_AA)
        return composed
