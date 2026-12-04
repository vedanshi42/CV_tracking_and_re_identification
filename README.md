# CV Tracking and Re-Identification

A multi-camera computer vision system for **person detection**, **camera-local tracking**, **cross-camera person re-identification (Re-ID)**, **zone occupancy & crowd analysis**, and **natural-language visual search (VLM)** over automatically captured person crops—with an interactive local OpenCV monitoring board.

For a complete file-by-file walkthrough, algorithm explanations, and design trade-offs, see [docs/components_and_features.md](docs/components_and_features.md).

---

## Key Capabilities & Tech Specs

| Component | Technology / Model | Purpose |
| --- | --- | --- |
| **Video Ingestion** | OpenCV `VideoCapture` (`MultiCameraSource` / `ConcurrentMultiCameraSource`) | Unified reader for video files, webcams, and HTTP/RTSP streams with per-live-camera threads and bounded latest-frame buffers (`stale` & `disconnected` health tracking). |
| **Person Detection** | Ultralytics **YOLO11s** (`yolo11s.pt`, COCO class `0`) | Detects people in each frame and returns pixel `(x1, y1, x2, y2)` bounding boxes and confidence scores. |
| **Local Tracking** | Ultralytics **ByteTrack** (independent per camera) | Assigns camera-local track IDs (`L:1`, `L:2`, ...) using two-stage motion/IoU association. Local IDs are never treated as Global IDs across cameras. |
| **Body Re-ID** | Torchreid **OSNet x0.25** (`osnet_x0_25_market1501.pth.tar`, 512-D) | Extracts normalized appearance vectors from person crops (`128x256`), averages samples per track, and matches conservatively to Global IDs (`G:1`, `G:2`, ...). |
| **Optional Face Re-ID** | OpenCV **YuNet** + **SFace** ONNX (`128-D`) | Extracts quality- and blur-filtered face embeddings to recover weak body matches or veto conflicting body matches. |
| **Identity Persistence** | **SQLite** (`data/identity_gallery.db`) | Persists Global IDs, body/face embeddings, observations, and lifecycle events atomically across restarts without storing raw images or PII. |
| **Camera Topology** | Configurable `min_seconds` / `max_seconds` rules | Optional travel-time constraints preventing impossible cross-camera jumps. |
| **Zone & Crowd Analytics** | Ray-casting foot-point polygon test + hysteresis rules | Tracks instantaneous occupancy, cumulative entries/exits, and `LOW`/`MODERATE`/`HIGH`/`CRITICAL` crowd status. |
| **Semantic Visual Search (VLM)** | **OpenCLIP** (`ViT-B-32`, `laion2b_s34b_b79k`) + `AutoVLMIndexer` | Automatically extracts quality-checked, duplicate-suppressed person crops on a non-blocking background thread and supports natural-language queries (e.g. *"person wearing a blue hoodie"*). |
| **Monitoring Board** | OpenCV GUI (`CVPersonDetectionPipeline`) | Aspect-preserving multi-camera grid + sidebar showing FPS, camera health, local/global IDs, zone footfall, and non-blocking VLM search results with crop thumbnail. |

---

## Fresh-Machine Setup (Windows PowerShell)

**Prerequisites:** Python 3.11 (recommended for Windows PyTorch/Ultralytics compatibility) and Git.

### 1. Clone and create a virtual environment

```powershell
git clone <your-repo-url>
cd CV_tracking_and_re_identification
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. Install dependencies

```powershell
# Core dependencies (Ultralytics, OpenCV, NumPy, PyYAML, SciPy, gdown, etc.)
python -m pip install -r requirements.txt

# Torchreid (required for OSNet Re-ID; installed from official source without build isolation)
python -m pip install --no-build-isolation --no-deps git+https://github.com/KaiyangZhou/deep-person-reid.git

# Optional VLM semantic search dependencies (OpenCLIP + Pillow)
python -m pip install open_clip_torch pillow
```

### 3. Download model weights

Model weights are excluded from Git (`.pt`, `.pth.tar`, etc.) and must be present on a newly cloned machine:

1. **YOLO11s (`yolo11s.pt`)**: Ultralytics automatically downloads `yolo11s.pt` on the first run if it is not in the project root.
2. **OSNet x0.25 Market-1501 checkpoint** (required when `reid.enabled: true`):
   ```powershell
   .\.venv\Scripts\gdown.exe https://drive.google.com/uc?id=1z1UghYvOTtjx7kEoRfmqSMu-z62J6MAj -O models\osnet_x0_25_market1501.pth.tar
   ```
3. **YuNet & SFace face ONNX models** (required when `reid.face.enabled: true`, or set `reid.face.enabled: false` in `configs/default.yaml`):
   ```powershell
   .\.venv\Scripts\python.exe scripts\download_face_models.py
   ```
4. **OpenCLIP (`ViT-B-32` / `laion2b_s34b_b79k`, ~600 MB)** (required for automatic VLM indexing & search):
   - By default, `vlm.allow_model_download: false` in `configs/default.yaml` so large weights are **not** downloaded silently.
   - To download and cache OpenCLIP weights on your first run, set `vlm.allow_model_download: true` in `configs/default.yaml` once (or pass `--allow-model-download` to `scripts/vlm_search.py`). Once cached under `~/.cache/huggingface/hub`, you can set `allow_model_download: false` again for offline operation.

---

## Configuration (`configs/default.yaml`)

Edit `configs/default.yaml` to match your cameras and preferences:

### Video File, Webcam, or Network Stream

```yaml
input:
  concurrent_live_sources: true
  live_buffer_size: 2
  stale_timeout_seconds: 5.0
  sources:
    - id: camera_1
      source_type: webcam
      camera_index: 0
    # - id: entrance_file
    #   source_type: video_file
    #   video_path: data/videos/entrance.mp4
    # - id: phone_camera
    #   source_type: stream
    #   stream_url: "http://192.168.1.5:8080/video"
```

- Each source needs a unique `id`.
- Relative paths are resolved from the project root.
- `zones` takes pixel polygons per `camera_id`, optional `capacity`, and optional `area_square_meters`.
- `camera_topology.enabled: true` enforces optional `[min_seconds, max_seconds]` travel times between camera pairs.
- `vlm.auto_index: true` automatically samples quality-filtered, deduplicated crops from live tracked people in a non-blocking background worker.

---

## Running the Application

```powershell
# Start the multi-camera pipeline and OpenCV monitoring board
.\.venv\Scripts\python.exe main.py

# Clear the persistent SQLite Global-ID gallery (only when intended)
.\.venv\Scripts\python.exe main.py --reset-identities
```

### Monitoring Board Keyboard Controls

- **`/`** -> type a natural-language description (e.g., `person wearing a blue hoodie`) -> **`Enter`**: runs a non-blocking VLM search and displays the top matches (grouped by Global ID when available) and top crop thumbnail in the sidebar.
- **`Esc`** (while typing search): cancels search input.
- **`Q`** or **`Esc`**: stops the pipeline and cleanly releases cameras, video writers, background workers, and SQLite.

---

## Tests & Offline Tools

Run the deterministic unit & integration test suite (requires no webcam, video files, or model downloads):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Offline VLM Search & Evaluation Scripts

```powershell
# Query automatically indexed crops from the command line
.\.venv\Scripts\python.exe scripts\vlm_search.py "person wearing a blue hoodie" --min-similarity 0.20 --group-by-global-id

# Index a custom JSON snapshot manifest offline
.\.venv\Scripts\python.exe scripts\vlm_index.py path\to\snapshots.json --allow-model-download

# Evaluate Re-ID on manually labelled person crops (isolated from live data/identity_gallery.db)
.\.venv\Scripts\python.exe scripts\evaluate_reid.py --ground-truth path\to\ground_truth.json

# Evaluate synthetic/offline CSV metrics
.\.venv\Scripts\python.exe scripts\evaluate.py data\samples\synthetic_evaluation.csv

# Standalone educational demos (separate from live pipeline)
.\.venv\Scripts\python.exe scripts\iou_demo.py
.\.venv\Scripts\python.exe scripts\homography_demo.py
```

---

## Project Layout

```text
CV_tracking_and_re_identification/
├── configs/
│   ├── default.yaml                  # Main runtime configuration
│   └── calibration_example.yaml      # Illustrative homography points
├── data/
│   ├── identity_gallery.db           # Persistent SQLite Global-ID gallery (runtime)
│   ├── vlm_crops/                    # Auto-extracted VLM person crops (runtime)
│   ├── vlm_snapshot_index.json       # Auto-generated VLM embedding index (runtime)
│   └── samples/                      # Synthetic & placeholder evaluation templates
├── docs/
│   └── components_and_features.md    # Complete architecture, file audit & learning guide
├── models/                           # OSNet, YuNet, and SFace model checkpoints
├── outputs/
│   ├── logs/pipeline.log             # Runtime & Re-ID decision log
│   ├── videos/                       # Recorded annotated outputs
│   └── evaluation/                   # Offline Re-ID evaluation outputs
├── scripts/                          # CLI evaluation, model download & VLM utilities
├── src/
│   ├── counting/                     # Polygon zone occupancy & cumulative footfall
│   ├── crowd/                        # Rule-based crowd level classification
│   ├── detection/                    # YOLO11s person detector wrapper
│   ├── evaluation/                   # Ground-truth-isolated Re-ID & CSV metrics
│   ├── experiments/                  # Standalone IoU & homography educational demos
│   ├── geometry/                     # Foot-point polygon check & camera topology
│   ├── input/                        # Video file, webcam, stream & concurrent readers
│   ├── pipeline/                     # Main pipeline orchestration & OpenCV board
│   ├── reid/                         # Cropper, OSNet, YuNet/SFace, aggregator, manager
│   ├── storage/                      # Thread-safe SQLite identity store
│   ├── tracking/                     # Per-camera ByteTrack wrapper
│   ├── utils/                        # FPSMeter
│   ├── visualization/                # FrameAnnotator
│   └── vlm/                          # AutoVLMIndexer, SnapshotIndex, OpenCLIP search
├── tests/                            # Unit & integration test suite (51 tests)
├── main.py                           # Application entrypoint
└── requirements.txt                  # Python dependencies
```
