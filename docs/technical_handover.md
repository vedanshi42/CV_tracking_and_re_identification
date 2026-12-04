# Technical handover

This map follows the repository code. `main.py` is the live entry point;
evaluation and VLM indexing/search are intentionally offline tools.

## A. End-to-end architecture

```text
default.yaml -> main.py -> named video sources -> FramePacket
  -> YOLO11s person Detection -> per-camera ByteTrack TrackedObject
  -> ReIDService -> OSNet body / optional YuNet+SFace -> GlobalIdentityManager
  -> SQLite gallery -> ZoneManager -> CrowdAnalyzer -> annotator/OpenCV board

evaluate_reid.py -> temporary SQLite gallery -> CSV/JSON/text metrics
vlm_index.py / VLMQueryController -> separate snapshot embedding cache
```

The live loop never consumes ground truth. It also never loads OpenCLIP until
an explicit VLM query is made.

## B. Important file map

| File | Main code | Responsibility, data flow |
| --- | --- | --- |
| `main.py` | `create_multicamera_source`, `build_pipeline` | YAML -> sources/components -> `CVPersonDetectionPipeline`. |
| `src/input/video_source.py` | `VideoSource`, `FramePacket`, `VideoMetadata` | BGR source contract -> tagged frame packets. Implementations under `src/input/` feed the pipeline. |
| `src/detection/detector.py` | `PersonDetector.detect`, `Detection` | BGR frame -> YOLO person boxes/confidence -> tracker and annotator. |
| `src/tracking/tracker.py` | `PersonTracker.update`, `TrackedObject` | detections/frame -> active per-camera ByteTrack IDs -> Re-ID, zones, board. |
| `src/reid/service.py` | `ReIDService.identify` | tracks/frame -> local-to-global ID mapping -> zones/annotation. |
| `src/reid/osnet_embedder.py`, `face_embedder.py` | `OSNetEmbedder`, `FaceEmbedder` | crop -> normalized body or optional face embedding -> manager. |
| `src/reid/embedding_aggregator.py` | `TrackEmbeddingAggregator` | periodic embeddings -> bounded representative feature -> manager. |
| `src/reid/global_identity_manager.py` | `GlobalIdentityManager.assign` | evidence -> conservative assignment/diagnostic -> SQLite and Re-ID service. |
| `src/storage/identity_store.py` | `SQLiteIdentityStore` | global identities, embeddings/events -> durable gallery -> later run. |
| `src/counting/zone_manager.py` | `ZoneManager.update` | tracks/IDs -> `ZoneOccupancy` -> crowd/board. |
| `src/crowd/analysis.py` | `CrowdAnalyzer.analyze` | occupancy -> `CrowdStatus` -> board. |
| `src/pipeline/cv_person_detection_pipeline.py` | `CVPersonDetectionPipeline.run` | orchestrates live packet -> annotated frame/state/video/window. |
| `src/evaluation/reid_evaluator.py` | `run_reid_evaluation` | labelled crops -> isolated predicted IDs and metrics -> output files. |
| `src/vlm/search.py` | `SnapshotIndex`, `VLMQueryController` | snapshot/text embedding cache -> ranked snapshot metadata. |

## C. Runtime execution flow

`MultiCameraSource.read()` returns a `FramePacket`. In
`CVPersonDetectionPipeline.run()`, `PersonDetector.detect()` produces
`Detection` objects and that camera's `PersonTracker.update()` returns
`TrackedObject`s. `ReIDService.identify()` crops the original frame, samples
OSNet using `TrackEmbeddingAggregator`, then calls
`GlobalIdentityManager.assign()` after enough evidence. The manager ranks body
cosine candidates, considers optional face/topology/active-track conflicts,
records lifecycle diagnostics and safely persists gallery updates. The returned
global IDs go to `ZoneManager.update()`, then `CrowdAnalyzer.analyze()`, and
finally the frame annotator and `_compose_dashboard()`.

## D. Important data structures

- `FramePacket`: source ID, BGR frame, source metadata, per-source sequence,
  monotonic timestamp.
- `Detection`: pixel `bbox`, confidence, class ID/name. `TrackedObject` adds
  a camera-local `track_id`.
- `TrackEmbeddingAggregator`: bounded normalized embeddings per camera/local
  track. `GlobalIdentity`: representative body vector, optional face vector,
  tracks/cameras and observations.
- `IdentityAssignment` / `MatchDiagnostic`: predicted global ID, decision,
  similarity, lifecycle and gallery-update outcome. They contain no ground
  truth.
- `ZoneOccupancy`: current local occupancy plus frame-to-frame entered/exited
  local IDs. `CrowdStatus`: occupancy percentage, optional density and level.

## E. Configuration map

`configs/default.yaml` is consumed by `main.py`. `input` configures sources
and latest-frame readers; `detection` goes to YOLO; `tracking.bytetrack` to
each tracker; `reid` to OSNet, sampling, manager thresholds and SQLite.
`reid.face.enabled` requires its configured local ONNX assets. Topology is
disabled until `camera_topology.enabled` is true. Empty `zones` disables zones
and crowd. `processing` controls the board/output. `vlm` creates only a lazy
controller.

## F. Model and algorithm map

- **YOLO11s** (`PersonDetector`): person boxes.
- **ByteTrack** (`PersonTracker`): local frame-to-frame association.
- **OSNet x0.25** (`OSNetEmbedder`): body appearance vector.
- **YuNet + SFace** (`FaceEmbedder`): optional independent face evidence.
- **GlobalIdentityManager**: conservative match, ambiguity/conflict handling,
  lifecycle and gallery persistence.
- **Custom IoU** (`src/experiments/iou.py`): educational demo only.
- **Homography** (`src/experiments/homography.py`): illustrative utility, not
  wired into live analytics.
- **CLIP/OpenCLIP** (`src/vlm/search.py`): optional offline text-to-snapshot
  search, not an identity model.

## G. Verified commands

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\evaluate_reid.py
.\.venv\Scripts\python.exe scripts\iou_demo.py
.\.venv\Scripts\python.exe scripts\homography_demo.py
.\.venv\Scripts\python.exe scripts\vlm_index.py data\samples\snapshots.json --allow-model-download
.\.venv\Scripts\python.exe scripts\vlm_search.py "person wearing a blue shirt" --allow-model-download
```

Live/evaluation commands need their local model files. VLM additionally needs
`open_clip_torch`, valid snapshots and accessible model weights.

## H. Limitations

**Implemented and tested:** source contracts, YOLO/ByteTrack adapters,
Re-ID lifecycle/persistence units, zones/crowd rule, offline evaluator,
IoU/homography units, and VLM cache/error behavior.

**Implemented but not validated with real footage:** topology timings,
multi-camera identity quality, face quality, zone capacities and VLM relevance.

**Partially implemented:** density is calculated but crowd level uses occupancy
percentage; concurrent reads reduce blocking but do not synchronize cameras;
VLM board queries user-created snapshots only.

**Not implemented:** hardware timestamp synchronization, automatic snapshot
collection, web dashboard/authentication, production-scale accuracy benchmark,
or calibrated homography analytics.

## I. Learning order

1. `configs/default.yaml`, `main.py`.
2. `src/input/video_source.py` and source implementations.
3. detector, tracker, then `cv_person_detection_pipeline.py`.
4. `reid/service.py`, aggregator, manager and SQLite store.
5. zone/crowd modules and visualization.
6. evaluator, VLM and experimental modules.
