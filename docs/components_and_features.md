# Components, Pipeline Flow, and Architecture Guide

This document is the single complete technical reference and codebase audit for **`CV_tracking_and_re_identification`**. It explains how the system works from raw video frames to multi-camera tracking, person re-identification (Re-ID), SQLite persistence, zone crowd analysis, and natural-language VLM visual search—written so that someone new to computer vision can understand both **what each file does** and **why each technology was chosen**.

---

## 1. The Big Picture: What Problem Does This Project Solve?

If you point two or more cameras at a space, you quickly hit four distinct computer vision problems:

1. **Detection ("Where are the people in this picture?")** — Finding bounding boxes around people in each single frame.
2. **Camera-Local Tracking ("Is this person in frame 101 the same box as frame 100?")** — Keeping a steady local ID (`L:1`, `L:2`) within *one* camera as people move.
3. **Cross-Camera Re-Identification ("Is `L:3` in Camera A the same physical person as `L:1` in Camera B?")** — Matching appearance across different cameras or across time after someone leaves and returns, assigning a **Global ID** (`G:1`).
4. **Analytics & Semantic Search ("How crowded is Zone X?" / "Find the person wearing a blue hoodie")** — Counting people inside polygons, checking camera travel-time rules, and making automatically captured person crops searchable with plain English text.

### End-to-End Architecture

```mermaid
flowchart LR
    CFG["configs/default.yaml"] --> MAIN["main.py"]
    MAIN --> SRC["MultiCameraSource / ConcurrentMultiCameraSource"]
    SRC -->|FramePacket| DET["PersonDetector (YOLO11s)"]
    DET -->|Detection list| TRK["Per-Camera PersonTracker (ByteTrack)"]
    TRK -->|TrackedObject L:id| REID["ReIDService"]
    REID -->|person crop| OSNET["OSNetEmbedder (512-D body)"]
    REID -->|optional face crop| FACE["FaceEmbedder (YuNet + SFace)"]
    OSNET --> AGG["TrackEmbeddingAggregator"]
    AGG --> GIM["GlobalIdentityManager"]
    FACE --> GIM
    TOPO["CameraTopology"] --> GIM
    GIM <--> DB["SQLiteIdentityStore (data/identity_gallery.db)"]
    TRK --> VLM_IDX["AutoVLMIndexer (bounded async queue)"]
    GIM -->|confirmed Global IDs| VLM_IDX
    VLM_IDX -->|OpenCLIP ViT-B-32| IDX["SnapshotIndex (data/vlm_snapshot_index.json)"]
    TRK --> ZONES["ZoneManager"]
    GIM -->|global_ids| ZONES
    ZONES --> CROWD["CrowdAnalyzer"]
    DET --> ANN["FrameAnnotator"]
    TRK --> ANN
    GIM --> ANN
    ZONES --> ANN
    CROWD --> ANN
    ANN --> BOARD["OpenCV Monitoring Board + VideoWriter"]
    IDX <--> VLM_Q["VLMQueryController (async / search)"]
    VLM_Q --> BOARD
```

### Critical Model Separation Rule

- **OSNet (+ optional YuNet/SFace)** is for **identity** (*"Is this the same person?"*).
- **OpenCLIP** is for **semantic description search** (*"Who is wearing a blue hoodie?"*).
- OpenCLIP similarity is **never** used to assign or merge Global IDs, and OSNet vectors are **never** used for text search.

---

## 2. Step-by-Step Pipeline Execution Flow

When you run `python main.py`:

1. **Startup & Validation (`main.py`)**
   - `configure_logging()` sets up console + `outputs/logs/pipeline.log`.
   - `configs/default.yaml` is loaded and checked by `validate_config()` (validates thresholds and numeric bounds).
   - `build_pipeline()` builds the camera sources, loads YOLO once, optionally initializes OSNet + optional YuNet/SFace + `SQLiteIdentityStore` + `CameraTopology`, optionally initializes `ZoneManager` + `CrowdAnalyzer`, and passes everything into `CVPersonDetectionPipeline`.
2. **Opening Camera Feeds (`CVPersonDetectionPipeline.run()`)**
   - `with self.source:` opens every configured video file, webcam, or stream.
   - If `input.concurrent_live_sources: true`, live webcams/streams each get a dedicated background capture thread and a small latest-frame queue (`live_buffer_size: 2`) so one slow/stalled camera never freezes the others. Recorded video files stay sequential so every frame is processed.
3. **Per-Frame Loop**
   - `self.source.read()` returns a dictionary `{camera_id: FramePacket}` (containing the BGR image, camera metadata, sequence number, and timestamp).
   - `_sync_camera_statuses()` updates `latest_state["cameras"]` with live feed health (`active`, `stale`, `disconnected`, `ended`, or `error`).
   - For each `FramePacket`:
     1. `FPSMeter.start()` begins timing processing speed.
     2. `PersonDetector.detect(frame)` runs YOLO11s (filtered to COCO class `0` = person) -> `list[Detection]`.
     3. That camera's *own independent* `PersonTracker.update(detections, frame)` runs ByteTrack -> `list[TrackedObject]` with local IDs (`L:1`, `L:2`, ...).
     4. If Re-ID is enabled and tracks exist, `ReIDService.identify(...)` crops each person from the **unannotated** original frame, samples OSNet (every `embedding_update_interval` frames) + optional face embedding, averages recent track samples via `TrackEmbeddingAggregator`, and asks `GlobalIdentityManager.assign()` for a conservative confirmed Global ID (`G:1`, `G:2`, ...).
     5. If `vlm.auto_index: true`, `AutoVLMIndexer.process_tracks(...)` syncs newly confirmed/corrected Global IDs, filters out blurry/tiny/duplicate crops, and pushes accepted crops onto a non-blocking bounded queue (`Queue.put_nowait`). A background worker thread encodes them with OpenCLIP and saves them to `data/vlm_crops/` + `data/vlm_snapshot_index.json`.
     6. If zones are configured, `ZoneManager.update(...)` checks each track's foot-point (`bottom_center(bbox)`) against polygon boundaries and updates instantaneous occupancy + cumulative entries/exits; `CrowdAnalyzer.analyze(...)` classifies `LOW`/`MODERATE`/`HIGH`/`CRITICAL`.
     7. `FPSMeter.stop()` records processing FPS, and `_update_state()` updates shared dashboard state under `self._state_lock`.
     8. `FrameAnnotator.annotate(...)` draws zone polygons, bounding boxes, `L:<id> | G:<gid>` labels, and frame telemetry.
     9. `_write_frame()` optionally writes the annotated video via OpenCV `VideoWriter`.
4. **Monitoring Board & Non-Blocking VLM Search**
   - `_compose_dashboard()` renders all camera tiles on the left (preserving aspect ratios) and live metrics, camera health, local/global IDs, zone footfall, and VLM search results (with top crop thumbnail) on the right.
   - Pressing `/` enters search mode; pressing `Enter` calls `VLMQueryController.submit_query()`, which runs text encoding + cosine search on a background thread so video playback never stutters.
5. **Graceful Shutdown**
   - Pressing `Q` or `Esc` (or reaching end-of-video on all files) runs the `finally:` block: stops writers, flushes `AutoVLMIndexer.close()`, closes `SQLiteIdentityStore`, releases cameras, and destroys OpenCV windows.

---

## 3. File-by-File Audit of the Repository

### Entrypoint & Config
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `main.py` | Parses `--reset-identities`, configures logging, validates YAML, constructs all runtime objects, runs `CVPersonDetectionPipeline`. | `configure_logging()`, `validate_config()`, `create_video_source()`, `create_multicamera_source()`, `build_pipeline()`, `main()` |
| `configs/default.yaml` | Central configuration for inputs, YOLO, ByteTrack, Re-ID, face models, zones, crowd thresholds, topology, display/output, and VLM. | YAML sections: `input`, `detection`, `tracking`, `reid`, `zones`, `crowd`, `camera_topology`, `processing`, `vlm` |
| `configs/calibration_example.yaml` | Illustrative 4-point homography calibration example (not used by live `main.py`). | `calibrations` |

### Camera Input Layer (`src/input/`)
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `src/input/video_source.py` | Defines the abstract source contract and standard frame container (`FramePacket`, `VideoMetadata`). | `VideoSource`, `FramePacket`, `VideoMetadata` |
| `src/input/_opencv_source.py` | Wraps `cv2.VideoCapture` for opening, querying FPS/size, reading BGR frames, and releasing cleanly. | `OpenCVVideoSource` |
| `src/input/video_file_source.py` | Recorded video adapter (`eof_is_normal=True`, `is_live=False`). | `VideoFileSource` |
| `src/input/webcam_source.py` | Local USB/integrated webcam adapter (`is_live=True`). | `WebcamSource` |
| `src/input/stream_source.py` | HTTP/RTSP stream adapter (`is_live=True`). | `StreamSource` |
| `src/input/multi_camera_source.py` | Sequential multi-source reader; tracks per-source `status` and isolates read errors so one broken feed doesn't crash others. | `MultiCameraSource` |
| `src/input/concurrent_multi_camera_source.py` | Spawns background capture threads with bounded latest-frame `Queue` for live sources; detects `stale` feeds (`stale_timeout_seconds`) and `disconnected` feeds. | `ConcurrentMultiCameraSource` |

### Detection & Local Tracking (`src/detection/`, `src/tracking/`)
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `src/detection/detector.py` | Loads Ultralytics YOLO once, runs inference on BGR frames filtered to `person_class_id`, returns pixel `xyxy` boxes + confidence. | `PersonDetector`, `Detection` |
| `src/tracking/tracker.py` | Wraps Ultralytics `BYTETracker` independently per camera; maps backend IDs to clean per-camera local IDs (`1, 2, ...`). | `PersonTracker`, `TrackedObject` |

### Cross-Camera Re-ID & Persistence (`src/reid/`, `src/storage/`)
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `src/reid/crop.py` | Clips `(x1, y1, x2, y2)` boxes to image dimensions and rejects invalid or tiny crops before Re-ID. | `extract_person_crop()` |
| `src/reid/osnet_embedder.py` | Loads OSNet x0.25 (`osnet_x0_25_market1501.pth.tar`), resizes crops to `128x256` (`W x H`), normalizes with ImageNet stats, returns L2-normalized 512-D vectors. | `OSNetEmbedder` |
| `src/reid/face_embedder.py` | Optional face evidence using OpenCV YuNet face detection + size/Laplacian-blur check + SFace alignment/128-D feature extraction. | `FaceEmbedder` |
| `src/reid/embedding_aggregator.py` | Samples each local track every `N` frames and computes an L2-normalized running average of recent embeddings. | `TrackEmbeddingAggregator`, `normalize_embedding()` |
| `src/reid/global_identity_manager.py` | Matches track embeddings against gallery using cosine similarity, ambiguity margin, active cross-camera conflict protection, optional face agreement/recovery, camera topology validation, and assignment lifecycle (`provisional` -> `confirmed`, `suspicious` -> `recovered`/`corrected`). Smooths gallery updates with conservative EMA (`gallery_ema_alpha`). | `GlobalIdentityManager`, `GlobalIdentity`, `IdentityAssignment`, `MatchDiagnostic`, `AssignmentState` |
| `src/reid/service.py` | Orchestrates crop extraction, OSNet/Face embedding, aggregation, and `GlobalIdentityManager` assignment for one camera's tracks. | `ReIDService` |
| `src/storage/identity_store.py` | Thread-safe SQLite storage (`data/identity_gallery.db`) using atomic `transaction()` writes. Persists Global IDs, body/face embeddings, associations, observations, and lifecycle events. Restores gallery on startup without restoring stale local track bindings. | `SQLiteIdentityStore` |

### Spatial Geometry, Zones, Topology, and Crowd (`src/geometry/`, `src/counting/`, `src/crowd/`)
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `src/geometry/polygon.py` | Computes person foot-point `(center_x, y2)` and tests polygon membership via ray casting + boundary check. | `bottom_center()`, `point_in_polygon()` |
| `src/geometry/camera_topology.py` | Validates optional directional camera transition times `[min_seconds, max_seconds]` (with tiny `[-0.25, 0)` concurrent clock-skew tolerance). | `CameraTopology`, `TransitionDecision` |
| `src/counting/zone_manager.py` | Assigns active tracked people inside each camera's polygons; outputs instantaneous `occupancy`, `entered_track_ids`, `exited_track_ids`, `cumulative_entries`, and `cumulative_exits`. | `ZoneManager`, `Zone`, `ZoneOccupancy` |
| `src/crowd/analysis.py` | Converts occupancy & capacity into `LOW`/`MODERATE`/`HIGH`/`CRITICAL`/`UNKNOWN` with `hysteresis_percentage`, plus uncalibrated `density_per_square_meter` if `area_square_meters` is given. | `CrowdAnalyzer`, `CrowdStatus` |

### VLM Visual Search (`src/vlm/`)
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `src/vlm/auto_indexer.py` | Automatically extracts quality-checked, duplicate-suppressed crops from live tracks on a bounded async queue (`put_nowait`), keeps `global_id` metadata synchronized, and indexes them via OpenCLIP in a background thread. | `AutoVLMIndexer`, `assess_crop_quality()`, `compute_visual_signature()`, `CropTask` |
| `src/vlm/search.py` | Thread-safe `SnapshotIndex` (vectorized cosine ranking, `min_similarity`, `group_by_global_id`, `max_records` eviction, atomic JSON `flush()`), lazy `OpenClipEmbedder` (safe cache-only check when `allow_model_download: false`), and async `VLMQueryController`. | `SnapshotIndex`, `OpenClipEmbedder`, `VLMQueryController`, `cosine_rank()` |
| `src/vlm/__init__.py` | Public VLM module exports. | — |

### Pipeline, Visualization, Metrics, Evaluation, and Scripts
| File | Responsibility in the Flow | Key Classes / Functions |
| --- | --- | --- |
| `src/pipeline/cv_person_detection_pipeline.py` | Main orchestration loop, per-camera `PersonTracker` & `FPSMeter`, `VideoWriter`, thread-safe `snapshot()`, and OpenCV monitoring board (`_compose_dashboard`, `_draw_vlm_panel`, `_handle_key`). | `CVPersonDetectionPipeline` |
| `src/visualization/annotator.py` | Draws zone polygons, bounding boxes, `L:`/`G:` labels, and camera FPS/count banner onto frames. | `FrameAnnotator` |
| `src/utils/metrics.py` | Rolling-window processing FPS counter. | `FPSMeter` |
| `src/evaluation/reid_evaluator.py` | Offline Re-ID evaluation isolated from live gallery and ground-truth-blind during prediction; computes Rank-1/Rank-5 retrieval and match/merge/split counts. | `load_annotations()`, `run_reid_evaluation()`, `write_evaluation_outputs()` |
| `src/evaluation/metrics.py` | Small metric helpers (`counting_errors`, `retrieval_accuracy`, `reid_summary`). | — |
| `src/experiments/iou.py`, `homography.py` | Educational standalone IoU matching and 4-point homography utilities (not wired into live pipeline). | `iou()`, `associate_by_iou()`, `CameraCalibration` |
| `scripts/download_face_models.py` | One-time downloader for YuNet and SFace ONNX models. | — |
| `scripts/evaluate_reid.py`, `evaluate.py` | Offline evaluation CLI scripts. | — |
| `scripts/vlm_index.py`, `vlm_search.py` | Offline manual manifest indexing and CLI natural-language search. | — |

---

## 4. Tech Stack & Why Each Component Was Chosen Over Alternatives

For someone learning computer vision, choosing the right tool is usually about balancing **accuracy**, **CPU/GPU speed**, **installation simplicity**, and **reliability on real footage**.

### 4.1 Video Input: OpenCV `VideoCapture` + `ConcurrentMultiCameraSource`
- **What it does:** Reads frames from `.mp4` files, USB webcams, and HTTP/RTSP streams.
- **Why chosen:** Single cross-platform Python API (`opencv-python`) with zero extra media-server dependencies. Wrapping live feeds in per-camera threads with `Queue(maxsize=2)` prevents a slow webcam or network hiccup from freezing other cameras and drops stale buffered frames so live latency stays low.
- **Alternatives & trade-offs:**
  - *GStreamer / PyAV / FFmpeg subprocesses:* Give finer RTSP/codec control, but add complex Windows binary setup. Our `VideoSource` interface isolates OpenCV so another backend can be plugged in later without touching detection or Re-ID.
  - *Unthreaded sequential reads (`MultiCameraSource`):* Still used for recorded video files so every frame is preserved, but unsuitable for live cameras if one stalls.

### 4.2 Person Detection: Ultralytics YOLO11s (`yolo11s.pt`)
- **What it does:** Finds bounding boxes around people in each frame (`classes=[0]`).
- **Why chosen:** Single-stage detector with fast inference, automatic letterboxing/coordinate unscaling, and clean Python API. `yolo11s` offers noticeably cleaner person bounding boxes than `yolo11n` (nano) at modest compute cost—cleaner boxes directly improve downstream OSNet Re-ID crops.
- **Alternatives & trade-offs:**
  - *Faster R-CNN:* Two-stage detector; high accuracy on tiny objects, but significantly slower for multi-camera real-time processing.
  - *SSD / MobileNet-SSD:* Very lightweight, but misses more occluded or distant people.
  - *RT-DETR:* Transformer-based detector with strong accuracy, heavier compute requirements on CPU.

### 4.3 Local Tracking: Ultralytics ByteTrack (`BYTETracker`)
- **What it does:** Links person boxes from frame to frame within *one* camera (`L:1`, `L:2`, ...).
- **Why chosen:** ByteTrack uses **two-stage motion + IoU matching** (matching confident boxes first, then recovering occluded/blurred people using lower-confidence detections) without needing a heavy appearance neural network on every single frame. Keeping one `BYTETracker` per camera guarantees clean per-camera track IDs.
- **Alternatives & trade-offs:**
  - *Simple IoU greedy matching (`src/experiments/iou.py`):* Fails as soon as two people cross or a detector misses 1–2 frames (no Kalman motion prediction).
  - *DeepSORT / StrongSORT:* Runs an appearance CNN on every frame inside the tracker—higher compute cost and couples appearance logic tightly into local tracking.
  - *BoT-SORT:* Adds camera-motion compensation, helpful for moving/handheld cameras, less needed for fixed CCTV/webcams.

### 4.4 Body Re-Identification: Torchreid OSNet x0.25 (`osnet_x0_25`)
- **What it does:** Converts a cropped person image (`128x256`) into a 512-dimensional normalized vector capturing multi-scale clothing color, silhouette, and texture.
- **Why chosen:** OSNet (Omni-Scale Network) was purpose-built for person Re-ID: it combines small local details (shoes, logos, stripes) with global outfit patterns. The `x0.25` width variant runs comfortably even on CPU (~few milliseconds per batch) while remaining isolated behind `OSNetEmbedder`.
- **Alternatives & trade-offs:**
  - *Larger OSNet (`osnet_x1_0`) or Vision Transformer Re-ID (TransReID):* Higher accuracy on large datasets, but much heavier on CPU and larger checkpoints.
  - *Using generic ImageNet CNNs (ResNet50):* Not trained for cross-camera person matching (Market-1501), so background clutter dominates similarity.
  - *Using CLIP for Re-ID:* CLIP learns broad semantic concepts (*"man in blue shirt"*), whereas OSNet learns fine-grained instance discrimination (*"this specific person vs another person also in a blue shirt"*).

### 4.5 Optional Face Evidence: OpenCV YuNet + SFace ONNX
- **What it does:** Detects faces inside sampled person crops, filters out tiny (`<48px`) or blurry faces, and extracts 128-D face embeddings.
- **Why chosen:** Built directly into `opencv-python` (`cv2.FaceDetectorYN` and `cv2.FaceRecognizerSF`) using small ONNX models—no `dlib` C++ compilation or `insightface` build headaches on Windows. Used conservatively as independent corroborating/veto evidence alongside OSNet.
- **Alternatives & trade-offs:**
  - *InsightFace / ArcFace (PyTorch/ONNXRuntime):* Higher unconstrained face recognition accuracy, heavier dependency footprint.
  - *Face-only Re-ID:* Fails whenever people face away from cameras or stand far away.

### 4.6 Identity Decision Logic: `GlobalIdentityManager` + `SQLiteIdentityStore`
- **Why conservative lifecycle rules instead of nearest-neighbor matching?**
  - Naive nearest-neighbor matching forces every person into an existing ID even on weak matches, causing permanent **identity merges** (two different people merged into `G:1`, which also corrupts the gallery vector).
  - Instead, `GlobalIdentityManager` requires: minimum track samples (`5`), `match_threshold` (`0.85`), `ambiguity_margin` (`0.08`), active cross-camera conflict guard, optional `CameraTopology` travel-time check, provisional confirmation (`3` observations or `>= 0.93`), quarantine (`suspicious`) + recovery/correction, and slow EMA gallery updates (`0.20`).
- **Why SQLite (`data/identity_gallery.db`)?**
  - Zero-config single-file relational database built into Python's standard library. Stores anonymous embeddings and full audit logs (`assignment_events`, `observations`) atomically via `transaction()` without storing raw images or names.
  - *Alternative:* PostgreSQL/pgvector or Redis—overkill for a single-machine pipeline.

### 4.7 Semantic Visual Search: OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`)
- **What it does:** Encodes automatically cropped person images and user English queries into the same 512-D space so you can search *"person wearing a blue hoodie"*.
- **Why chosen:** OpenCLIP maps images and text directly into one cosine-comparable vector space in ~10–30 ms per crop/query, supporting open-vocabulary clothing/color/accessory queries without predefined class labels.
- **Why bounded async indexing (`AutoVLMIndexer`) instead of running on every frame?**
  - Running CLIP on every frame synchronously would drop camera FPS dramatically and save thousands of nearly identical JPEGs. Quality filtering + visual duplicate suppression + bounded `Queue` + background worker thread keeps live camera FPS unaffected while automatically populating searchable appearances.
- **Alternatives & trade-offs:**
  - *Image captioning + LLM/keyword search (BLIP/LLaVA):* Richer descriptions, but orders of magnitude slower, heavier VRAM/RAM, and rigid text matching.
  - *Attribute classifiers (PAR / StrongBaseline):* Fast, but limited to a fixed list of attributes (cannot search arbitrary phrases like *"green sweater with backpack"*).

### 4.8 Zone Counting, Crowd Analysis, and Monitoring Board
- **ZoneManager + CrowdAnalyzer:** Uses `bottom_center(bbox)` (the person's feet, which lie on the floor plane rather than shifting with camera height like bounding box centers) + ray-casting polygon test. Tracks instantaneous occupancy separately from cumulative entries/exits, and uses hysteresis (`5%`) so crowd status doesn't flicker rapidly at thresholds.
- **OpenCV Monitoring Board:** Zero web-server overhead, low-latency local display with aspect-preserved tiles, camera health, local/global IDs, zone occupancy/footfall, and async `/` text search with crop thumbnail. *(Alternative: Streamlit/FastAPI web UI—better for remote access/auth, excluded to keep the core pipeline lean.)*

---

## 5. Configuration Reference (`configs/default.yaml`)

- `input`: `sources` list (`id`, `source_type`: `webcam`/`video_file`/`stream`), `concurrent_live_sources` (`true`), `live_buffer_size` (`2`), `stale_timeout_seconds` (`5.0`).
- `detection`: `model` (`yolo11s.pt`), `confidence_threshold` (`0.50`), `person_class_id` (`0`), `device`.
- `tracking`: `enabled`, `name` (`bytetrack`), `bytetrack` (`track_high_thresh`, `track_low_thresh`, `new_track_thresh`, `track_buffer`, `match_thresh`, `fuse_score`).
- `reid`: `enabled`, `model_path`, `embedding_update_interval` (`10`), `min_crop_width/height` (`41`/`50`), `new_identity_min_embeddings` (`5`), `known_identity_min_embeddings` (`5`), `match_threshold` (`0.85`), `ambiguity_margin` (`0.08`), `allow_simultaneous_cross_camera` (`false`), `strong_match_threshold` (`0.93`), `contradiction_threshold` (`0.65`), `gallery_update_threshold` (`0.90`), `gallery_ema_alpha` (`0.20`), `persistence_enabled`, `database_path`, `face.*`.
- `zones` & `crowd`: `polygon` (pixel `[x, y]` list), `capacity`, `area_square_meters`; `crowd.thresholds.{moderate, high, critical}` and `hysteresis_percentage`.
- `camera_topology`: `enabled`, `transitions: [{from_camera, to_camera, min_seconds, max_seconds}]`.
- `processing`: `display`, `save_output`, `output_path`, `fallback_fps`, `codec`.
- `vlm`: `auto_index` (`true`), `allow_model_download` (`false`), `model_name` (`ViT-B-32`), `pretrained` (`laion2b_s34b_b79k`), `index_path`, `crops_dir`, `similarity_threshold` (`0.20` — typical CLIP ViT-B-32 matches score `0.20–0.35`, unlike OSNet's `0.85+`), `group_by_global_id` (`true`), `sample_interval_frames` (`15`), `min_interval_seconds` (`1.0`), `force_refresh_seconds` (`12.0`), `max_crops_per_track` (`6`), `max_indexed_crops` (`500`), `duplicate_similarity_threshold` (`0.97`), `min_confidence` (`0.50`), `min_crop_width/height` (`48`/`80`), `min_blur_variance` (`25.0`), `max_queue_size` (`32`).

---

## 6. Data Directories & Artifacts

- `models/`: `osnet_x0_25_market1501.pth.tar`, `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx` (plus `yolo11s.pt` in project root).
- `data/`:
  - `identity_gallery.db`: persistent anonymous SQLite Re-ID gallery (gitignored).
  - `vlm_crops/` & `vlm_snapshot_index.json`: automatically extracted person crops and OpenCLIP embeddings (gitignored).
  - `samples/synthetic_evaluation.csv` & `samples/reid_evaluation/ground_truth.json`: evaluation inputs (synthetic/placeholder; live matching never reads ground truth).
- `outputs/`:
  - `logs/pipeline.log`: runtime and Re-ID decision logs (gitignored).
  - `videos/`: recorded annotated feeds (gitignored).
  - `evaluation/`: isolated Re-ID evaluation outputs (`predictions.csv`, `metrics.json`, `evaluation_summary.txt`).

---

## 7. Known Limitations & Unimplemented Capabilities

- **Appearance is not identity proof:** OSNet and SFace can confuse people wearing similar uniforms, under heavy occlusion, poor lighting, or low resolution.
- **No hardware frame synchronization:** Concurrent live feeds use host timestamps; frames across cameras can differ by tens of milliseconds.
- **Per-camera zone occupancy:** Global IDs inside a zone are reported, but overlapping views across two different cameras are not automatically deduplicated into a single room count.
- **Uncalibrated crowd density:** `density_per_square_meter` divides occupancy by user-entered `area_square_meters`; `src/experiments/homography.py` is not wired into live counting.
- **CLIP score sensitivity:** CLIP ViT-B-32 text-image similarity depends on prompt wording and crop quality; tune `vlm.similarity_threshold` (default `0.20`) based on observed matches.
- **No bundled labelled real-camera benchmark:** `data/samples/reid_evaluation/ground_truth.json` is empty (`[]`), so real-world accuracy metrics require supplying labelled crops.
- **Local OpenCV UI only:** No web dashboard, remote browser stream, or authentication.

---

## 8. Recommended Learning Sequence (Novice to Full Mastery)

1. `configs/default.yaml` — see every runtime switch before reading code.
2. `main.py` — see how YAML sections wire into Python classes.
3. `src/input/video_source.py` -> `multi_camera_source.py` -> `concurrent_multi_camera_source.py` — understand `FramePacket` and non-blocking capture.
4. `src/detection/detector.py` -> `src/tracking/tracker.py` — understand YOLO `Detection` vs camera-local ByteTrack `TrackedObject`.
5. `src/reid/crop.py` -> `osnet_embedder.py` -> `embedding_aggregator.py` -> `face_embedder.py` — see how images become normalized vectors.
6. `src/reid/global_identity_manager.py` -> `service.py` -> `src/storage/identity_store.py` — study conservative matching, lifecycle states, and SQLite persistence.
7. `src/geometry/polygon.py`, `camera_topology.py` -> `src/counting/zone_manager.py` -> `src/crowd/analysis.py`.
8. `src/vlm/auto_indexer.py` -> `src/vlm/search.py` — see quality filtering, duplicate suppression, bounded async queues, and OpenCLIP search.
9. `src/pipeline/cv_person_detection_pipeline.py` -> `src/visualization/annotator.py` — trace the complete main loop and OpenCV dashboard.
10. `src/evaluation/reid_evaluator.py` & `tests/` — learn how every module is verified safely without ground-truth leakage.
