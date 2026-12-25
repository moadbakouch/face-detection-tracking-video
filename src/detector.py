"""Phase 2: Feature Extraction / Face Detection.

Provides four lightweight, publicly pretrained face detection modes that run
smoothly on CPU (including Apple Silicon M-series):
- ``hybrid`` (default): Adaptive **YuNet ONNX + ResNet-10 SSD** fusion. Runs
  ultra-fast YuNet (with 5-point facial landmarks & head roll) first, and
  automatically engages ResNet-10 SSD rescue + landmark-preserving box fusion
  whenever a tracked face turns to profile, moves close-up, or enters low light.
- ``yunet``: OpenCV Zoo YuNet (ONNX, ~228 KB) — ultra-lightweight modern DNN
  with 5-point facial landmarks.
- ``dnn``: OpenCV ResNet-10 SSD (FP16 Caffe, ~5.2 MB) with NMS deduplication.
- ``haar``: OpenCV Haar Cascade frontal face classifier with NMS deduplication.

Includes fast LUT-based low-light gamma rescue and geometric sanity filtering
to suppress background false positives while preserving recall on angled faces.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

DetectorType = Literal["hybrid", "yunet", "dnn", "haar"]
DETECTOR_CYCLE: tuple[DetectorType, ...] = ("hybrid", "yunet", "dnn", "haar")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOTXT = PROJECT_ROOT / "models" / "deploy.prototxt"
DEFAULT_CAFFEMODEL = PROJECT_ROOT / "models" / "res10_300x300_ssd_iter_140000_fp16.caffemodel"
DEFAULT_YUNET = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"

Landmarks5 = tuple[
    tuple[int, int],
    tuple[int, int],
    tuple[int, int],
    tuple[int, int],
    tuple[int, int],
]


@dataclass(frozen=True)
class Detection:
    """Single detected face bounding box in ``(x, y, w, h)`` pixel coordinates.

    When produced by YuNet / Hybrid, ``landmarks`` carries the 5 facial keypoints:
    ``(right_eye, left_eye, nose_tip, right_mouth, left_mouth)``.
    """

    x: int
    y: int
    w: int
    h: int
    confidence: float
    landmarks: Landmarks5 | None = None

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    @property
    def roll_degrees(self) -> float | None:
        """Estimated head roll angle in degrees from the eye landmarks."""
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


@lru_cache(maxsize=8)
def _gamma_lut(gamma_key: int) -> np.ndarray:
    """Precomputed uint8 lookup table for fast low-light gamma lift."""
    gamma = gamma_key / 100.0
    table = np.array([min(255, int(round(((i / 255.0) ** gamma) * 255.0))) for i in range(256)], dtype=np.uint8)
    return table


def _enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Apply fast LUT gamma lift only when a frame is genuinely dark/underexposed."""
    mean_luma = float(frame[::8, ::8].mean())
    if mean_luma >= 68.0:
        return frame
    gamma_key = 52 if mean_luma < 38.0 else 66
    return cv2.LUT(frame, _gamma_lut(gamma_key))


def _clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    w = x2 - x1
    h = y2 - y1
    if w < 18 or h < 18:
        return None
    return (x1, y1, w, h)


def _is_valid_face_geometry(
    bbox: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
    landmarks: Landmarks5 | None = None,
) -> bool:
    """Filter out anatomically impossible bounding boxes and background false positives."""
    x, y, w, h = bbox
    aspect = w / float(max(1, h))
    if aspect < 0.42 or aspect > 1.85:
        return False

    # Reject full-frame border artifacts
    area_ratio = (w * h) / float(max(1, frame_w * frame_h))
    if area_ratio > 0.90:
        return False

    if landmarks is not None and len(landmarks) >= 5:
        r_eye, l_eye, _nose, r_mouth, l_mouth = landmarks
        # Landmarks should stay roughly inside an expanded box around the face
        pad_x = max(12, int(w * 0.25))
        pad_y = max(12, int(h * 0.25))
        for lx, ly in landmarks:
            if not (x - pad_x <= lx <= x + w + pad_x and y - pad_y <= ly <= y + h + pad_y):
                return False
        # Eyes should not be significantly below the mouth (filters texture/ceiling artifacts)
        eye_y = 0.5 * (r_eye[1] + l_eye[1])
        mouth_y = 0.5 * (r_mouth[1] + l_mouth[1])
        if mouth_y < eye_y - max(6.0, h * 0.08):
            return False

    return True


def _box_iou(a: Detection, b: Detection) -> float:
    ax1, ay1, aw, ah = a.bbox
    bx1, by1, bw, bh = b.bbox
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax1 + aw, bx1 + bw)
    inter_y2 = min(ay1 + ah, by1 + bh)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


def _nms_detections(detections: list[Detection], iou_threshold: float = 0.4) -> list[Detection]:
    """Suppress overlapping duplicate detections using Non-Maximum Suppression."""
    if len(detections) <= 1:
        return detections
    boxes = [[d.x, d.y, d.w, d.h] for d in detections]
    scores = [float(d.confidence) for d in detections]
    indices = cv2.dnn.NMSBoxes(boxes, scores, score_threshold=0.0, nms_threshold=iou_threshold)
    if len(indices) == 0:
        return []
    flat = [int(i) for i in np.asarray(indices).flatten()]
    return [detections[i] for i in flat]


def _fuse_detections(
    primary: list[Detection],
    secondary: list[Detection],
    iou_threshold: float = 0.35,
) -> list[Detection]:
    """Fuse YuNet (primary, with landmarks) and ResNet-10 SSD (secondary) detections.

    Consensus detections receive a confidence boost while preserving YuNet landmarks;
    unmatched secondary detections rescue profile, close-up, or partially occluded faces.
    """
    fused: list[Detection] = []
    used_secondary: set[int] = set()

    for p in primary:
        best_idx = -1
        best_iou = iou_threshold
        for idx, s in enumerate(secondary):
            if idx in used_secondary:
                continue
            iou = _box_iou(p, s)
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            used_secondary.add(best_idx)
            s = secondary[best_idx]
            # Weighted average favoring YuNet's tighter box while boosting consensus confidence
            w_p, w_s = 0.70, 0.30
            fx = int(round(w_p * p.x + w_s * s.x))
            fy = int(round(w_p * p.y + w_s * s.y))
            fw = int(round(w_p * p.w + w_s * s.w))
            fh = int(round(w_p * p.h + w_s * s.h))
            boosted_conf = min(0.995, max(p.confidence, s.confidence) + 0.04)
            fused.append(
                Detection(
                    x=fx,
                    y=fy,
                    w=fw,
                    h=fh,
                    confidence=boosted_conf,
                    landmarks=p.landmarks,
                )
            )
        else:
            fused.append(p)

    for idx, s in enumerate(secondary):
        if idx not in used_secondary:
            fused.append(s)

    return _nms_detections(fused, iou_threshold=0.40)


class FaceDetector:
    """Unified wrapper around Hybrid (YuNet+SSD), YuNet (ONNX), ResNet-10 SSD (Caffe), and Haar."""

    def __init__(
        self,
        detector_type: DetectorType = "hybrid",
        confidence_threshold: float = 0.55,
        prototxt_path: Path | str = DEFAULT_PROTOTXT,
        caffemodel_path: Path | str = DEFAULT_CAFFEMODEL,
        yunet_path: Path | str = DEFAULT_YUNET,
        min_face_size: tuple[int, int] = (32, 32),
        nms_threshold: float = 0.38,
        low_light_rescue: bool = True,
    ) -> None:
        if detector_type not in DETECTOR_CYCLE:
            raise ValueError(f"Unsupported detector_type '{detector_type}'. Use one of {DETECTOR_CYCLE}.")
        self.detector_type: DetectorType = detector_type
        self.confidence_threshold = confidence_threshold
        self.prototxt_path = Path(prototxt_path)
        self.caffemodel_path = Path(caffemodel_path)
        self.yunet_path = Path(yunet_path)
        self.min_face_size = min_face_size
        self.nms_threshold = nms_threshold
        self.low_light_rescue = low_light_rescue

        self._net: cv2.dnn.Net | None = None
        self._yunet: cv2.FaceDetectorYN | None = None
        self._yunet_input_size: tuple[int, int] | None = None
        self._yunet_score_thresh: float | None = None
        self._haar: cv2.CascadeClassifier | None = None
        self._load_active_backend()

    def _can_use_caffe(self) -> bool:
        return (
            hasattr(cv2.dnn, "readNetFromCaffe")
            and self.prototxt_path.is_file()
            and self.caffemodel_path.is_file()
        )

    def _load_dnn(self) -> cv2.dnn.Net | None:
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            warnings.warn(
                f"OpenCV {cv2.__version__} does not include Caffe loader (readNetFromCaffe); "
                "falling back to YuNet ONNX detector.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.detector_type = "yunet"
            self._load_yunet((320, 320), self.confidence_threshold)
            return None

        if self._net is None:
            if not self.prototxt_path.is_file() or not self.caffemodel_path.is_file():
                raise FileNotFoundError(
                    f"ResNet-10 SSD model files not found at '{self.prototxt_path}' and '{self.caffemodel_path}'. "
                    "Run `python scripts/download_models.py` to fetch them."
                )
            net = cv2.dnn.readNetFromCaffe(str(self.prototxt_path), str(self.caffemodel_path))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._net = net
        return self._net

    def _load_yunet(self, input_size: tuple[int, int], score_threshold: float) -> cv2.FaceDetectorYN:
        if self._yunet is None:
            if not self.yunet_path.is_file():
                raise FileNotFoundError(
                    f"YuNet ONNX model not found at '{self.yunet_path}'. "
                    "Run `python scripts/download_models.py` to fetch it."
                )
            self._yunet = cv2.FaceDetectorYN.create(
                str(self.yunet_path),
                "",
                input_size,
                score_threshold=score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=5000,
            )
            self._yunet_input_size = input_size
            self._yunet_score_thresh = score_threshold
        else:
            if self._yunet_input_size != input_size:
                self._yunet.setInputSize(input_size)
                self._yunet_input_size = input_size
            if self._yunet_score_thresh != score_threshold:
                self._yunet.setScoreThreshold(score_threshold)
                self._yunet_score_thresh = score_threshold
        return self._yunet

    def _load_haar(self) -> cv2.CascadeClassifier:
        if self._haar is None:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            classifier = cv2.CascadeClassifier(str(cascade_path))
            if classifier.empty():
                raise RuntimeError(f"Failed to load Haar Cascade from {cascade_path}")
            self._haar = classifier
        return self._haar

    def _load_active_backend(self) -> None:
        if self.detector_type == "hybrid":
            self._load_yunet((320, 320), max(0.40, self.confidence_threshold - 0.10))
            if self._can_use_caffe():
                self._load_dnn()
        elif self.detector_type == "dnn":
            self._load_dnn()
        elif self.detector_type == "yunet":
            self._load_yunet((320, 320), self.confidence_threshold)
        else:
            self._load_haar()

    def toggle(self) -> DetectorType:
        """Cycle between Hybrid (YuNet+SSD), YuNet (ONNX), ResNet-10 SSD, and Haar Cascade."""
        available: tuple[DetectorType, ...] = (
            DETECTOR_CYCLE if hasattr(cv2.dnn, "readNetFromCaffe") else ("yunet", "haar")
        )
        idx = (available.index(self.detector_type) + 1) % len(available) if self.detector_type in available else 0
        self.detector_type = available[idx]
        self._load_active_backend()
        return self.detector_type

    def detect(
        self,
        frame: np.ndarray,
        *,
        expected_faces: int = 0,
        min_confidence: float | None = None,
    ) -> list[Detection]:
        """Detect faces in a BGR frame and return geometry-validated, deduplicated detections."""
        detect_frame = _enhance_low_light(frame) if self.low_light_rescue else frame
        thresh = self.confidence_threshold if min_confidence is None else min_confidence

        if self.detector_type == "hybrid":
            return self._detect_hybrid(detect_frame, expected_faces=expected_faces, threshold=thresh)
        if self.detector_type == "dnn":
            return self._detect_dnn(detect_frame, threshold=thresh)
        if self.detector_type == "yunet":
            return self._detect_yunet(detect_frame, threshold=thresh)
        return self._detect_haar(detect_frame)

    def _detect_hybrid(
        self,
        frame: np.ndarray,
        *,
        expected_faces: int = 0,
        threshold: float,
    ) -> list[Detection]:
        # Primary pass: ultra-fast YuNet with 5-point landmarks
        primary = self._detect_yunet(frame, threshold=threshold)

        # Rescue pass: engage ResNet-10 SSD when YuNet misses a face, has low confidence,
        # or fewer faces than expected active tracks (profile / close-up / occluded face)
        needs_rescue = (
            len(primary) == 0
            or len(primary) < expected_faces
            or any(d.confidence < max(0.68, threshold + 0.10) for d in primary)
        )
        if needs_rescue and self._can_use_caffe():
            secondary = self._detect_dnn(frame, threshold=max(0.45, threshold - 0.05))
            if secondary:
                return _fuse_detections(primary, secondary, iou_threshold=0.35)
        return primary

    def _detect_dnn(self, frame: np.ndarray, *, threshold: float | None = None) -> list[Detection]:
        net = self._load_dnn()
        if net is None:
            return self._detect_yunet(frame, threshold=threshold)

        min_conf = self.confidence_threshold if threshold is None else threshold
        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )
        net.setInput(blob)
        raw = net.forward()

        detections: list[Detection] = []
        for i in range(raw.shape[2]):
            confidence = float(raw[0, 0, i, 2])
            if confidence < min_conf:
                continue
            box = raw[0, 0, i, 3:7] * np.array([width, height, width, height])
            x1, y1, x2, y2 = box.astype(int)
            clamped = _clamp_box(x1, y1, x2, y2, width, height)
            if clamped is not None and _is_valid_face_geometry(clamped, width, height):
                x, y, w, h = clamped
                detections.append(Detection(x=x, y=y, w=w, h=h, confidence=confidence))
        return _nms_detections(detections, iou_threshold=self.nms_threshold)

    def _detect_yunet(self, frame: np.ndarray, *, threshold: float | None = None) -> list[Detection]:
        min_conf = self.confidence_threshold if threshold is None else threshold
        height, width = frame.shape[:2]
        yunet = self._load_yunet((width, height), min_conf)
        _, faces = yunet.detect(frame)

        detections: list[Detection] = []
        if faces is None:
            return detections
        for row in faces:
            x, y, w, h = (int(round(v)) for v in row[:4])
            confidence = float(row[-1])
            if confidence < min_conf:
                continue
            clamped = _clamp_box(x, y, x + w, y + h, width, height)
            if clamped is None:
                continue
            cx, cy, cw, ch = clamped
            landmarks: Landmarks5 | None = None
            if len(row) >= 14:
                pts = tuple(
                    (
                        max(0, min(width - 1, int(round(row[4 + k * 2])))),
                        max(0, min(height - 1, int(round(row[5 + k * 2])))),
                    )
                    for k in range(5)
                )
                landmarks = pts  # type: ignore[assignment]
            if _is_valid_face_geometry(clamped, width, height, landmarks=landmarks):
                detections.append(
                    Detection(x=cx, y=cy, w=cw, h=ch, confidence=confidence, landmarks=landmarks)
                )
        return _nms_detections(detections, iou_threshold=self.nms_threshold)

    def _detect_haar(self, frame: np.ndarray) -> list[Detection]:
        classifier = self._load_haar()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = classifier.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=self.min_face_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        height, width = frame.shape[:2]
        detections: list[Detection] = []
        for x, y, w, h in rects:
            clamped = _clamp_box(int(x), int(y), int(x + w), int(y + h), width, height)
            if clamped is not None and _is_valid_face_geometry(clamped, width, height):
                cx, cy, cw, ch = clamped
                detections.append(Detection(x=cx, y=cy, w=cw, h=ch, confidence=1.0))
        return _nms_detections(detections, iou_threshold=self.nms_threshold)

    @property
    def label(self) -> str:
        if self.detector_type == "hybrid":
            return "Hybrid (YuNet + SSD)"
        if self.detector_type == "dnn":
            return "ResNet-10 SSD (DNN)"
        if self.detector_type == "yunet":
            return "YuNet (ONNX + 5-pt)"
        return "Haar Cascade"
