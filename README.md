# Face Detection and Tracking in Video

Lightweight, real-time **Face Detection and Multi-Face Trajectory Tracking** built with Python and OpenCV — powered by **publicly pretrained** ultra-lightweight models (zero training required) and designed to run smoothly at high FPS on **Apple Silicon (MacBook Pro M4)** as well as any standard CPU.

> **Academic Reference — Sujet 3 : Face Detection and Tracking in Video (Image / Vidéo)**
> Compatible with live webcam streams and offline video clips (e.g., *YouTube Faces Dataset* / *CelebA*).

---

## Architecture (4 Phases)

| Phase | Specification | Implementation |
|---|---|---|
| **1. Preprocessing** | Histogram Equalization to standardize per-frame facial lighting | [`src/preprocessing.py`](src/preprocessing.py) — Luminance-channel **CLAHE** (default, preserves natural skin tones) and **Global Histogram Equalization** on YCrCb (`Y` channel), toggleable live |
| **2. Feature Extraction / Detection** | OpenCV Haar Cascade or ultra-lightweight DNN (**ResNet-10 SSD**) | [`src/detector.py`](src/detector.py) — Pretrained **OpenCV ResNet-10 SSD FP16** (`5.2 MB`, bundled), **OpenCV Zoo YuNet ONNX** (`228 KB`, bundled), and **Haar Cascade** |
| **3. Learning / Tracker Initialization** | Lightweight CPU trackers (**KCF** / **CSRT**) | [`src/tracker.py`](src/tracker.py) — Cross-version **KCF** (Kernelized Correlation Filters, fastest) & **CSRT** (higher scale/rotation robustness) initialized per detected face |
| **4. Recognition / Real-Time Inference** | Frame-by-frame tracking & trajectory identification | [`src/tracker.py`](src/tracker.py) & [`src/visualizer.py`](src/visualizer.py) — Hybrid Detect-then-Track with IoU + centroid association, persistent **Face IDs**, fading **trajectory trails**, motion arrows, live HUD, MP4 export, and CSV trajectory logging |

---

## Why It Runs So Smoothly on MacBook Pro M4

- **Zero heavy deep-learning frameworks:** Only `opencv-contrib-python` and `numpy` (native Apple Silicon `arm64` wheels — no PyTorch, TensorFlow, or Rosetta).
- **Pretrained weights included (~5.4 MB total):** Clone and run immediately without any training step.
- **Native macOS camera backend:** Automatically selects `cv2.CAP_AVFOUNDATION` on macOS for fast, low-latency FaceTime HD / Continuity Camera capture.
- **Hybrid Detect-then-Track:** Runs the DNN detector once every `15` frames (configurable) and uses ultra-fast **KCF** tracking on intermediate frames, keeping CPU load minimal and frame rate locked smooth.

---

## Quick Start (macOS / Apple Silicon M4)

```bash
# 1. Clone the repository
git clone https://github.com/moadbakouch/face-detection-tracking-video.git
cd face-detection-tracking-video

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install lightweight native dependencies
pip install -r requirements.txt

# 4. Run live webcam face detection & tracking!
python main.py
```

> **macOS Camera Permission:** The first time you run `python main.py`, macOS will prompt for camera access for Terminal (or your IDE). If denied, enable it in **System Settings → Privacy & Security → Camera**.

---

## Usage Examples

### Live Webcam (Default: ResNet-10 SSD + KCF + CLAHE)
```bash
python main.py
```

### Switch Detector or Tracker
```bash
# Ultra-lightweight YuNet ONNX (228 KB) + CSRT tracker
python main.py --detector yunet --tracker csrt

# Classic Haar Cascade + KCF + Global Histogram Equalization
python main.py --detector haar --tracker kcf --preprocess global
```

### Process a Video File (e.g., YouTube Faces / CelebA clip) & Export Results
```bash
python main.py \
  --source path/to/video.mp4 \
  --detector dnn \
  --tracker kcf \
  --preprocess clahe \
  --output outputs/tracked.mp4 \
  --export-csv outputs/trajectories.csv
```
Add `--no-display` for headless batch processing.

### Live Keyboard Shortcuts (During Demo)
| Key | Action |
|---|---|
| `e` | Cycle preprocessing (**CLAHE** → **Global Histogram Equalization** → **Off**) |
| `d` | Switch detector (**Hybrid YuNet + SSD** → **YuNet ONNX** → **ResNet-10 SSD** → **Haar Cascade**) |
| `t` | Toggle tracker (**KCF** ↔ **CSRT**) |
| `v` | Switch live camera index (`0` ↔ `1`, e.g. MacBook Pro Camera vs Continuity Camera) |
| `l` | Toggle 5-point facial landmarks & head roll overlay |
| `p` | Toggle real-time elliptical face privacy blur |
| `b` | Toggle Before/After split-screen lighting comparison |
| `w` | Start / Stop live annotated MP4 video recording (`outputs/recording_*.mp4`) |
| `i` | Toggle top-right live face thumbnail inspector cards |
| `h` | Toggle HUD visibility (clean full-frame view) |
| `c` | Clear trajectory trails |
| `r` | Reset tracks and force immediate re-detection |
| `s` | Save high-res PNG snapshot (`outputs/snapshot_*.png`) |
| `q` / `ESC` | Quit |

---

## Benchmarking & Testing

Run the comparative benchmark (prints a Markdown table of FPS and ms/frame for your report):
```bash
# Quick synthetic benchmark
python scripts/benchmark.py

# Or benchmark on your own video file
python scripts/benchmark.py --source path/to/video.mp4
```

Run the automated test suite:
```bash
pytest -v
```

Re-download or SHA-256 verify the public pretrained model weights at any time:
```bash
python scripts/download_models.py
```

---

## Project Structure

```text
face-detection-tracking-video/
├── main.py                      # CLI entry point (webcam & video files)
├── requirements.txt             # Lightweight native dependencies
├── models/
│   ├── deploy.prototxt                                  # OpenCV ResNet-10 SSD architecture
│   ├── res10_300x300_ssd_iter_140000_fp16.caffemodel    # Pretrained ResNet-10 SSD (FP16, 5.2 MB)
│   └── face_detection_yunet_2023mar.onnx                # Pretrained OpenCV Zoo YuNet (228 KB)
├── src/
│   ├── preprocessing.py         # Phase 1: CLAHE & Global Histogram Equalization (YCrCb)
│   ├── detector.py              # Phase 2: ResNet-10 SSD DNN, YuNet ONNX & Haar Cascade
│   ├── tracker.py               # Phase 3 & 4: KCF/CSRT Multi-Face Tracker + Trajectory History
│   ├── visualizer.py            # Bounding boxes, fading trajectory trails, velocity arrow & HUD
│   └── pipeline.py              # End-to-end loop, macOS AVFoundation capture, MP4 & CSV export
├── scripts/
│   ├── download_models.py       # Official model downloader with SHA-256 verification
│   └── benchmark.py             # Detector x Tracker FPS & latency comparison
└── tests/
    └── test_pipeline.py         # Unit & end-to-end integration tests
```

---

## Public Pretrained Models & Attribution

- **ResNet-10 SSD (FP16 Caffe):** Official OpenCV DNN Face Detector (`opencv/opencv` & `opencv/opencv_3rdparty`).
- **YuNet (ONNX):** Official OpenCV Model Zoo (`opencv/opencv_zoo`, MIT License).
- **Haar Cascade (`haarcascade_frontalface_default.xml`):** Bundled with OpenCV (`cv2.data.haarcascades`).

## License

MIT License — see [LICENSE](LICENSE).
