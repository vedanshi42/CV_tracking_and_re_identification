# CV Tracking and Re-identification

## Day 1: person detection and camera-local tracking

The Day 1 application reads video from a file, webcam, or network URL; detects people with a pretrained YOLO model; associates detections across frames with ByteTrack; draws boxes, confidence, local track IDs, frame number, and processing FPS; and can display and record annotated output.

Each configured input has a stable ID. The pipeline keeps a separate ByteTrack instance and local ID space for every input, so overlapping numeric IDs from different cameras are expected. This is not cross-camera Re-ID: no global person identity is inferred.

## Setup

Python 3.11 is recommended for the Windows PyTorch and Ultralytics packages.
From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The first run downloads the configured model weights (default `yolo11s.pt`) if they are not already cached. A working PyTorch installation is required by Ultralytics.

## Configure and run

Edit `configs/default.yaml`. `input.sources` is a list, so the same pipeline can
read multiple feeds. Each entry needs a unique `id` and a source type (`video_file`
or the `video` alias, `webcam`, or `stream`).

### Video file

```yaml
input:
  sources:
    - id: lobby
      source_type: video_file
      video_path: data/videos/input.mp4
```

Put the video at that path, then run:

```powershell
python main.py
```

Relative input and output paths are resolved from the project root.

### Webcam

```yaml
input:
  sources:
    - id: laptop
      source_type: webcam
      camera_index: 0
```

Change `camera_index` to select another local or USB camera.

### Network or smartphone camera stream

```yaml
input:
  sources:
    - id: phone
      source_type: stream
      stream_url: "http://192.168.1.5:8080/video"
```

Use a URL exposed by the streaming app and reachable from this computer. The URL and codec must be supported by the OpenCV backend installed on the machine.
If a specific backend is needed, set `backend` to its numeric OpenCV backend ID globally under `input` or separately for a feed.

### Multiple feeds

Add more named entries under `input.sources`, for example a webcam and network stream together. `MultiCameraSource.read()` returns one `FramePacket` per feed per cycle. The packet includes the source ID, BGR frame, source metadata, per-feed sequence number, and monotonic capture timestamp. Live sources use independent latest-frame readers by default. They are not hardware-synchronized; set `input.concurrent_live_sources: false` to read feeds sequentially in configuration order.

### Detection, tracking, and output options

- `detection.model`: Ultralytics model path or name. `yolo11s.pt` is a small pretrained model suitable for a baseline.
- `detection.confidence_threshold`: minimum score passed to ByteTrack. It is set to `0.1` so ByteTrack can use lower-confidence detections in its second association stage.
- `detection.person_class_id`: class index for person, `0` in COCO models.
- `detection.device`: `null` for automatic selection, `cpu`, or a device such as `0` for the first CUDA GPU.
- `tracking.enabled`: turn tracking on or off. `tracking.bytetrack` contains ByteTrack association and lost-track settings.
- `processing.display`: show one annotated window per configured feed.
- `processing.save_output`: enable annotated recording. A single feed uses `output_path`; multiple feeds add each feed ID to the filename.
- `processing.fallback_fps`: output FPS used if a live source does not report a valid FPS. File output uses its source FPS when available.
- `processing.codec`: four-character OpenCV codec, `mp4v` by default.

Press **q** or **Escape** in a display window to stop. Sources, writers, and windows are released during normal shutdown or an error. If an output writer cannot initialize, the application reports the path and continues processing without recording that feed.

## Tests

Run the unit suite without a webcam or downloaded model:

```powershell
python -m unittest discover -s tests -v
```

These tests use mock detector and tracker backends. They validate configuration, detection formatting and empty detections, camera-local ID mapping, and pipeline cleanup. They do not prove that local PyTorch, model weights, a specific camera, stream URL, or video codec works on a particular machine.

## Execution flow

```text
main.py
  ├─ reads configs/default.yaml
  ├─ creates named video sources
  ├─ loads PersonDetector once
  └─ CVPersonDetectionPipeline.run()
       ├─ MultiCameraSource.read() → {camera_id: FramePacket}
       ├─ PersonDetector.detect(frame) → person detections
       ├─ PersonTracker.update(detections, frame) → local tracks
       ├─ FrameAnnotator.annotate(...) → annotated frame
       ├─ optional display and VideoWriter output
       └─ release sources, writers, and windows
```

### Module responsibilities

- `src/input/`: shared source interface and OpenCV implementations. It only produces frames and metadata; it contains no detection or tracking logic.
- `src/detection/detector.py`: loads YOLO once, filters to the configured person class, and returns absolute-pixel `[x1, y1, x2, y2]` boxes, confidence, class ID, and class name. YOLO internally resizes/letterboxes and normalizes frames for inference, then Ultralytics maps boxes back to original image coordinates.
- `src/tracking/tracker.py`: adapts detections to Ultralytics ByteTrack and returns active boxes with camera-local IDs. ByteTrack matches detections frame-to-frame using motion prediction and box overlap; `track_buffer` controls how many missed frames a track can remain recoverable. Long occlusions or similar overlapping people can still cause IDs to be lost or switch.
- `src/visualization/annotator.py`: draws boxes and labels, using stable colors for local track IDs, plus frame, person, track, source-FPS, and processing-FPSb information.
- `src/utils/metrics.py`: measures time spent in detection and tracking. This processing FPS is not the camera's capture FPS; both are shown separately when source FPS is available.
- `src/pipeline/cv_person_detection_pipeline.py`: connects sources, detection, per-camera tracking, Re-ID, annotation, display, and output writers.

## Library choices and alternatives

- **Ultralytics YOLO** provides pretrained weights and a concise Python
  inference API. The small `yolo11n.pt` model favors speed and easy
  experimentation, with lower accuracy than larger models. Faster R-CNN can improve accuracy in some settings but is generally slower; SSD is also lightweight but may miss small or crowded people; RT-DETR is a newer transformer-based alternative with different speed and hardware tradeoffs.
  The detector wrapper isolates model-specific code for later replacement.
- **ByteTrack** is used through Ultralytics' tracker implementation. It uses high- and low-confidence detections to maintain tracks without requiring an appearance embedding model. DeepSORT adds appearance features and may help through occlusions at extra compute and setup cost. BoT-SORT adds motion and optional camera compensation, and OC-SORT changes motion association. The `PersonTracker` wrapper keeps that choice separate from the pipeline.
- **OpenCV VideoCapture** provides one familiar backend interface for files, webcams, and supported network streams. FFmpeg or GStreamer can provide more control over stream protocols and buffering, but add backend-specific setup. The concrete source classes isolate OpenCV so those can be considered later.

## Current limitations

- Live webcams and streams are captured independently with a small latest-frame
  buffer. This reduces blocking but is not hardware-level synchronization.
- Global IDs are conservative estimates based on visible body/face appearance.
  Similar clothing, occlusion, blur, and poor lighting can still prevent a
  reliable match; uncertain tracks intentionally remain unassigned.
- Camera-local track IDs are never restored as live mappings after restart:
  ByteTrack can reuse IDs such as `L:1`, so persistent associations are history
  only and every new run requires fresh Re-ID evidence.
- Output encoding depends on the OpenCV build and installed codecs.
- A network URL can be selected and attempted, but whether it connects depends on reachability, credentials, stream format, and the installed backend.

## Day 3: Multi-camera Re-ID

The pipeline now adds optional cross-camera appearance matching after local
ByteTrack tracking:

```text
Local track -> original-frame crop -> OSNet embedding -> track feature average
            -> cosine similarity gallery -> Global Person ID when confident
```

`L:3` means ByteTrack’s local track 3. `G:12` means the conservative Re-ID
gallery considers this track to be Global Person 12. A local ID from one camera
never becomes the same global identity as the same numeric local ID from another
camera without an appearance match.

The default Re-ID model is OSNet x0.25 with the official Market-1501 checkpoint
at `models/osnet_x0_25_market1501.pth.tar`. The checkpoint is ignored by Git.
The `reid` YAML section controls model device, sampling, feature history,
matching threshold, ambiguity handling, crop minimums, and active cross-camera
conflict protection. See [Day 3 Re-ID notes](docs/day3_reid.md) for the full
architecture, model preprocessing, gallery behavior, limits, and trade-offs.

Torchreid is installed from its official source because it does not publish a
usable PyPI package for this environment. After creating a fresh environment,
install the regular dependencies, then run:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps git+https://github.com/KaiyangZhou/deep-person-reid.git
```

The checkpoint can be downloaded with:

```powershell
.\.venv\Scripts\gdown.exe https://drive.google.com/uc?id=1z1UghYvOTtjx7kEoRfmqSMu-z62J6MAj -O models\osnet_x0_25_market1501.pth.tar
```

## Current improvements

- Global-ID appearance galleries persist in SQLite at `data/identity_gallery.db`
  and are available on the next run; old local track mappings are retained only
  as history and are not reused.
- Re-ID decisions record candidate score, second-best score, margin, threshold,
  and reason. This makes mismatches inspectable in logs and pipeline state.
- Live webcams and streams can use independent short frame buffers through
  `input.concurrent_live_sources`.
- YAML can define polygon zones. Current visible local tracks are counted using
  each box's bottom-centre point. `CrowdAnalyzer` classifies zone occupancy from
  configured capacity thresholds.
- Optional topology configuration can prevent impossible camera transitions.
- `python main.py` opens one simple OpenCV dashboard window. Live camera feeds
  are shown on the left; current people, Global IDs, camera status, zone counts,
  and crowd level appear on the right. Press `Q` or `Esc` to stop cleanly.
- Face Re-ID uses OpenCV YuNet detection plus SFace embeddings, sampled only
  when body Re-ID samples a valid person crop. Face and body evidence remain
  independent: a reliable face can recover a weak body match, while conflicting
  evidence is deferred rather than merged. Download models once with
  `python scripts/download_face_models.py`.
- The local OpenCV board preserves feed aspect ratios and automatically fits the
  display. It groups people/Global-ID counts, camera health, and zone state in a
  readable side panel.
- Current conservative Re-ID defaults require five sampled embeddings for a new
  local track, use a body threshold of `0.85`, and reject close body candidates
  with an ambiguity margin below `0.08`. When usable face evidence conflicts
  with a stored face embedding, the body-only match is deferred.
- Matching decisions, including face availability and face similarity, are
  recorded in `outputs/logs/pipeline.log`.

Clear the persistent anonymous identity gallery only when intended:

```powershell
.\.venv\Scripts\python.exe main.py --reset-identities
```

Further details are in [architecture](docs/architecture.md),
[identity matching](docs/identity_matching.md), [database](docs/database.md),
[camera configuration](docs/camera_configuration.md), and
[limitations](docs/limitations.md).

## Phase 2 offline tools

These tools are independent of `main.py`; they do not alter live detection,
tracking, Re-ID, or the monitoring board.

```powershell
# Evaluate manually labelled person crops. The evaluator uses a temporary
# SQLite gallery under outputs/evaluation and never reads or changes the live
# data/identity_gallery.db.
.\.venv\Scripts\python.exe scripts\evaluate_reid.py

# IoU and homography are tested educational modules. Illustrative calibration
# points are in configs/calibration_example.yaml and are not real calibration.

# Optional VLM text search. It requires caller-created person snapshots and a
# JSON manifest containing snapshot_path, camera_id, timestamp, local_track_id,
# and optional predicted_global_id. Install open_clip_torch separately, then explicitly
# allow its model download/cache step.
.\.venv\Scripts\python.exe scripts\vlm_index.py data\samples\snapshots.json --allow-model-download
.\.venv\Scripts\python.exe scripts\vlm_search.py "person wearing a blue shirt" --allow-model-download
```

The VLM is offline search only: it is never loaded by normal application
startup, does not run on live frames, and text similarity is not identity proof.

When the OpenCV monitoring board is open, press `/`, type a text query, and
press `Enter`. The top result from the same offline index appears in the side
panel. If no index/model is configured, the board shows a setup message instead
of interrupting the live camera pipeline.
