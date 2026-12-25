"""Phase 2: Feature Extraction / Face Detection.

Provides three lightweight, publicly pretrained face detectors that run smoothly
on CPU (including Apple Silicon M-series):
- ``dnn``: OpenCV ResNet-10 SSD (FP16 Caffe model, ~5.2 MB) — the exact DNN model
  specified in Sujet 3. On OpenCV 5.x (which removed Caffe support), it gracefully
  falls back to YuNet ONNX with a warning so the app never crashes.
- ``yunet``: OpenCV Zoo YuNet (ONNX, ~228 KB) — ultra-lightweight modern DNN face
  detector supported natively in both OpenCV 4.8+ and OpenCV 5.x.
- ``haar``: OpenCV Haar Cascade frontal face classifier (bundled with OpenCV) —
  classic lightweight baseline.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

DetectorType = Literal["dnn", "yunet", "haar"]
DETECTOR_CYCLE: tuple[DetectorType, ...] = ("dnn", "yunet", "haar")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROTOTXT = PROJECT_ROOT / "models" / "deploy.prototxt"
DEFAULT_CAFFEMODEL = PROJECT_ROOT / "models" / "res10_300x300_ssd_iter_140000_fp16.caffemodel"
DEFAULT_YUNET = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass(frozen=True)
class Detection:
    """Single detected face bounding box in ``(x, y, w, h)`` pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    confidence: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)


def _clamp_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    w = x2 - x1
    h = y2 - y1
    if w < 16 or h < 16:
        return None
    return (x1, y1, w, h)


class FaceDetector:
    """Unified wrapper around ResNet-10 SSD (Caffe), YuNet (ONNX), and Haar Cascade."""

    def __init__(
        self,
        detector_type: DetectorType = "dnn",
        confidence_threshold: float = 0.55,
        prototxt_path: Path | str = DEFAULT_PROTOTXT,
        caffemodel_path: Path | str = DEFAULT_CAFFEMODEL,
        yunet_path: Path | str = DEFAULT_YUNET,
        min_face_size: tuple[int, int] = (36, 36),
    ) -> None:
        if detector_type not in DETECTOR_CYCLE:
            raise ValueError(f"Unsupported detector_type '{detector_type}'. Use one of {DETECTOR_CYCLE}.")
        self.detector_type: DetectorType = detector_type
        self.confidence_threshold = confidence_threshold
        self.prototxt_path = Path(prototxt_path)
        self.caffemodel_path = Path(caffemodel_path)
        self.yunet_path = Path(yunet_path)
        self.min_face_size = min_face_size

        self._net: cv2.dnn.Net | None = None
        self._yunet: cv2.FaceDetectorYN | None = None
        self._yunet_input_size: tuple[int, int] | None = None
        self._haar: cv2.CascadeClassifier | None = None
        self._load_active_backend()

    def _load_dnn(self) -> cv2.dnn.Net | None:
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            warnings.warn(
                f"OpenCV {cv2.__version__} does not include Caffe loader (readNetFromCaffe); "
                "falling back to YuNet ONNX detector.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.detector_type = "yunet"
            self._load_yunet((320, 320))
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

    def _load_yunet(self, input_size: tuple[int, int]) -> cv2.FaceDetectorYN:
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
                score_threshold=self.confidence_threshold,
                nms_threshold=0.3,
                top_k=5000,
            )
            self._yunet_input_size = input_size
        elif self._yunet_input_size != input_size:
            self._yunet.setInputSize(input_size)
            self._yunet_input_size = input_size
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
        if self.detector_type == "dnn":
            self._load_dnn()
        elif self.detector_type == "yunet":
            self._load_yunet((320, 320))
        else:
            self._load_haar()

    def toggle(self) -> DetectorType:
        """Cycle between ResNet-10 SSD (DNN), YuNet (ONNX), and Haar Cascade live."""
        available: tuple[DetectorType, ...] = (
            DETECTOR_CYCLE if hasattr(cv2.dnn, "readNetFromCaffe") else ("yunet", "haar")
        )
        idx = (available.index(self.detector_type) + 1) % len(available) if self.detector_type in available else 0
        self.detector_type = available[idx]
        self._load_active_backend()
        return self.detector_type

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect faces in a BGR frame and return a list of :class:`Detection`."""
        if self.detector_type == "dnn":
            return self._detect_dnn(frame)
        if self.detector_type == "yunet":
            return self._detect_yunet(frame)
        return self._detect_haar(frame)

    def _detect_dnn(self, frame: np.ndarray) -> list[Detection]:
        net = self._load_dnn()
        if net is None:
            return self._detect_yunet(frame)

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
            if confidence < self.confidence_threshold:
                continue
            box = raw[0, 0, i, 3:7] * np.array([width, height, width, height])
            x1, y1, x2, y2 = box.astype(int)
            clamped = _clamp_box(x1, y1, x2, y2, width, height)
            if clamped is not None:
                x, y, w, h = clamped
                detections.append(Detection(x=x, y=y, w=w, h=h, confidence=confidence))
        return detections

    def _detect_yunet(self, frame: np.ndarray) -> list[Detection]:
        height, width = frame.shape[:2]
        yunet = self._load_yunet((width, height))
        _, faces = yunet.detect(frame)

        detections: list[Detection] = []
        if faces is None:
            return detections
        for row in faces:
            x, y, w, h = (int(round(v)) for v in row[:4])
            confidence = float(row[-1])
            if confidence < self.confidence_threshold:
                continue
            clamped = _clamp_box(x, y, x + w, y + h, width, height)
            if clamped is not None:
                cx, cy, cw, ch = clamped
                detections.append(Detection(x=cx, y=cy, w=cw, h=ch, confidence=confidence))
        return detections

    def _detect_haar(self, frame: np.ndarray) -> list[Detection]:
        classifier = self._load_haar()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = classifier.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=self.min_face_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        height, width = frame.shape[:2]
        detections: list[Detection] = []
        for x, y, w, h in rects:
            clamped = _clamp_box(int(x), int(y), int(x + w), int(y + h), width, height)
            if clamped is not None:
                cx, cy, cw, ch = clamped
                detections.append(Detection(x=cx, y=cy, w=cw, h=ch, confidence=1.0))
        return detections

    @property
    def label(self) -> str:
        if self.detector_type == "dnn":
            return "ResNet-10 SSD (DNN)"
        if self.detector_type == "yunet":
            return "YuNet (ONNX DNN)"
        return "Haar Cascade"
