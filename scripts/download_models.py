#!/usr/bin/env python3
"""Download and verify the official pretrained OpenCV face detection models.

Models fetched (total ~5.4 MB):
1. OpenCV ResNet-10 SSD (FP16 Caffe, ~5.2 MB) — official OpenCV DNN face detector.
2. OpenCV Zoo YuNet (ONNX, ~228 KB) — ultra-lightweight modern DNN face detector.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MODEL_SPECS: tuple[dict[str, str], ...] = (
    {
        "filename": "deploy.prototxt",
        "url": "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt",
        "sha256": "dcd661dc48fc9de0a341db1f666a2164ea63a67265c7f779bc12d6b3f2fa67e9",
    },
    {
        "filename": "res10_300x300_ssd_iter_140000_fp16.caffemodel",
        "url": (
            "https://raw.githubusercontent.com/opencv/opencv_3rdparty/"
            "dnn_samples_face_detector_20180205_fp16/res10_300x300_ssd_iter_140000_fp16.caffemodel"
        ),
        "sha256": "510ffd2471bd81e3fcc88a5beb4eae4fb445ccf8333ebc54e7302b83f4158a76",
    },
    {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": (
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_models(force: bool = False) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in MODEL_SPECS:
        target = MODELS_DIR / spec["filename"]
        if target.is_file() and not force:
            actual = sha256_file(target)
            if actual == spec["sha256"]:
                print(f"[OK] {spec['filename']} (verified)")
                continue
            print(f"[WARN] Checksum mismatch for {spec['filename']}, re-downloading...")

        print(f"[DL] Downloading {spec['filename']}...")
        urllib.request.urlretrieve(spec["url"], target)
        actual = sha256_file(target)
        if actual != spec["sha256"]:
            raise RuntimeError(
                f"SHA256 mismatch for {spec['filename']}: expected {spec['sha256']}, got {actual}"
            )
        print(f"[OK] {spec['filename']} ({target.stat().st_size / 1024:.1f} KB, verified)")


if __name__ == "__main__":
    ensure_models()
