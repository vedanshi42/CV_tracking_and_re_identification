"""Automatic person crop extraction and bounded async CLIP indexing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
from queue import Empty, Full, Queue
import re
from threading import Event, RLock, Thread
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from src.reid.crop import extract_person_crop
from src.tracking.tracker import TrackedObject

from .search import OpenClipEmbedder, SnapshotIndex

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CropTask:
    camera_id: str
    local_track_id: int
    global_id: Optional[int]
    frame_sequence: int
    timestamp: float
    confidence: float
    crop_bgr: np.ndarray


@dataclass
class _TrackSampleState:
    last_frame_sequence: int = -10_000
    last_timestamp: float = 0.0
    last_signature: Optional[np.ndarray] = None
    enqueued_count: int = 0


def compute_visual_signature(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute a tiny normalized BGR spatial descriptor (<0.1ms) for duplicate suppression."""
    tiny = cv2.resize(crop_bgr, (16, 24), interpolation=cv2.INTER_AREA)
    vector = tiny.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0.0 else vector


def assess_crop_quality(
    frame: np.ndarray,
    bbox: Sequence[float],
    confidence: float,
    min_confidence: float = 0.50,
    min_width: int = 48,
    min_height: int = 80,
    min_aspect_ratio: float = 1.0,
    max_aspect_ratio: float = 5.0,
    min_blur_variance: float = 25.0,
    min_contrast_std: float = 10.0,
) -> Optional[np.ndarray]:
    """Extract and quality-filter a person crop; returns BGR view or None."""
    if confidence < min_confidence:
        return None
    crop = extract_person_crop(frame, bbox, min_width=min_width, min_height=min_height)
    if crop is None:
        return None
    height, width = crop.shape[:2]
    aspect_ratio = height / float(width)
    if not (min_aspect_ratio <= aspect_ratio <= max_aspect_ratio):
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) < min_contrast_std:
        return None
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_var < min_blur_variance:
        return None
    return crop


class AutoVLMIndexer:
    """Extract suitable tracked person crops and index them asynchronously with OpenCLIP."""

    def __init__(
        self,
        index: SnapshotIndex,
        crops_dir: str | Path = "data/vlm_crops",
        enabled: bool = True,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: Optional[str] = None,
        allow_model_download: bool = False,
        sample_interval_frames: int = 15,
        min_interval_seconds: float = 1.0,
        force_refresh_seconds: float = 12.0,
        max_crops_per_track: int = 6,
        duplicate_similarity_threshold: float = 0.97,
        min_confidence: float = 0.50,
        min_crop_width: int = 48,
        min_crop_height: int = 80,
        min_blur_variance: float = 25.0,
        max_queue_size: int = 32,
        flush_interval: int = 10,
        embedder_factory: Optional[Callable[[], Any]] = None,
    ):
        self.index = index
        self.crops_dir = Path(crops_dir)
        self.enabled = bool(enabled)
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.allow_model_download = bool(allow_model_download)
        self.sample_interval_frames = max(1, int(sample_interval_frames))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.force_refresh_seconds = max(0.0, float(force_refresh_seconds))
        self.max_crops_per_track = max(1, int(max_crops_per_track))
        self.duplicate_similarity_threshold = float(duplicate_similarity_threshold)
        self.min_confidence = float(min_confidence)
        self.min_crop_width = int(min_crop_width)
        self.min_crop_height = int(min_crop_height)
        self.min_blur_variance = float(min_blur_variance)
        self.flush_interval = max(1, int(flush_interval))
        self._embedder_factory = embedder_factory

        self._queue: Queue[CropTask] = Queue(maxsize=max(1, int(max_queue_size)))
        self._track_states: dict[tuple[str, int], _TrackSampleState] = {}
        self._track_global_ids: dict[tuple[str, int], Optional[int]] = {}
        self._lock = RLock()
        self._stop = Event()
        self._worker: Optional[Thread] = None
        self._embedder = None
        self._embedder_failed = False

        self.status_message = "Auto-indexing ready (lazy)" if self.enabled else "Auto-indexing disabled"
        self.enqueued_count = 0
        self.indexed_count = 0
        self.dropped_count = 0
        self.duplicate_count = 0
        self.filtered_count = 0

        if self.enabled:
            self._worker = Thread(target=self._worker_loop, name="vlm-auto-indexer", daemon=True)
            self._worker.start()

    def sync_global_ids(self, camera_id: str, global_ids: Mapping[int, int]) -> None:
        """Keep indexed and queued crop metadata aligned with latest Global ID assignments."""
        if not global_ids:
            return
        with self._lock:
            for local_track_id, global_id in global_ids.items():
                key = (camera_id, int(local_track_id))
                previous = self._track_global_ids.get(key)
                if previous != global_id:
                    self._track_global_ids[key] = global_id
                    self.index.update_global_id(camera_id, int(local_track_id), global_id)

    def process_tracks(
        self,
        camera_id: str,
        frame: np.ndarray,
        tracks: Sequence[TrackedObject],
        global_ids: Mapping[int, int],
        frame_sequence: int,
        timestamp: float,
    ) -> int:
        """Sample suitable person crops from active tracks and queue them without blocking."""
        self.sync_global_ids(camera_id, global_ids)
        if not self.enabled or self._embedder_failed or not tracks:
            return 0

        queued_now = 0
        for track in tracks:
            key = (camera_id, int(track.track_id))
            with self._lock:
                state = self._track_states.setdefault(key, _TrackSampleState())
                if state.enqueued_count >= self.max_crops_per_track:
                    continue
                if frame_sequence - state.last_frame_sequence < self.sample_interval_frames:
                    continue
                if timestamp - state.last_timestamp < self.min_interval_seconds:
                    continue

            crop = assess_crop_quality(
                frame=frame,
                bbox=track.bbox,
                confidence=track.confidence,
                min_confidence=self.min_confidence,
                min_width=self.min_crop_width,
                min_height=self.min_crop_height,
                min_blur_variance=self.min_blur_variance,
            )
            if crop is None:
                self.filtered_count += 1
                continue

            signature = compute_visual_signature(crop)
            with self._lock:
                state = self._track_states[key]
                if state.last_signature is not None:
                    similarity = float(np.dot(signature, state.last_signature))
                    elapsed = timestamp - state.last_timestamp
                    if (
                        similarity >= self.duplicate_similarity_threshold
                        and elapsed < self.force_refresh_seconds
                    ):
                        self.duplicate_count += 1
                        state.last_frame_sequence = frame_sequence
                        continue

                task = CropTask(
                    camera_id=camera_id,
                    local_track_id=int(track.track_id),
                    global_id=self._track_global_ids.get(key, global_ids.get(track.track_id)),
                    frame_sequence=int(frame_sequence),
                    timestamp=float(timestamp),
                    confidence=float(track.confidence),
                    crop_bgr=crop.copy(),
                )
                try:
                    self._queue.put_nowait(task)
                    state.last_frame_sequence = frame_sequence
                    state.last_timestamp = timestamp
                    state.last_signature = signature
                    state.enqueued_count += 1
                    self.enqueued_count += 1
                    queued_now += 1
                except Full:
                    self.dropped_count += 1
        return queued_now

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        if self._embedder_factory is not None:
            self._embedder = self._embedder_factory()
        else:
            self._embedder = OpenClipEmbedder(
                model_name=self.model_name,
                pretrained=self.pretrained,
                device=self.device,
                allow_model_download=self.allow_model_download,
            )
        return self._embedder

    def _worker_loop(self) -> None:
        pending_flush = 0
        while not self._stop.is_set() or not self._queue.empty():
            try:
                task = self._queue.get(timeout=0.1)
            except Empty:
                if pending_flush > 0:
                    self.index.flush()
                    pending_flush = 0
                continue

            try:
                if self._embedder_failed:
                    continue
                embedder = self._get_embedder()
                crop_path = self._save_crop(task)
                if hasattr(embedder, "encode_bgr"):
                    embedding = embedder.encode_bgr(task.crop_bgr)
                else:
                    embedding = embedder.image(crop_path)
                with self._lock:
                    latest_gid = self._track_global_ids.get(
                        (task.camera_id, task.local_track_id),
                        task.global_id,
                    )
                iso_time = datetime.fromtimestamp(task.timestamp, tz=timezone.utc).isoformat()
                metadata = {
                    "snapshot_path": str(crop_path),
                    "camera_id": task.camera_id,
                    "timestamp": iso_time,
                    "timestamp_epoch": task.timestamp,
                    "local_track_id": task.local_track_id,
                    "global_id": latest_gid,
                    "frame_sequence": task.frame_sequence,
                    "confidence": round(task.confidence, 4),
                    "auto_indexed": True,
                }
                self.index.add(metadata, embedding)
                self.indexed_count += 1
                pending_flush += 1
                self.status_message = f"Indexed {self.index.count()} crops"
                if pending_flush >= self.flush_interval:
                    self.index.flush()
                    pending_flush = 0
            except Exception as exc:
                self._embedder_failed = True
                self.status_message = f"VLM indexing paused: {exc}"
                LOGGER.warning("VLM auto-indexer paused: %s", exc)
            finally:
                self._queue.task_done()

        if pending_flush > 0:
            self.index.flush()

    def _save_crop(self, task: CropTask) -> Path:
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        safe_cam = re.sub(r"[^A-Za-z0-9_.-]+", "_", task.camera_id)
        ts_ms = int(task.timestamp * 1000)
        filename = f"{safe_cam}_L{task.local_track_id}_F{task.frame_sequence}_{ts_ms}.jpg"
        path = self.crops_dir / filename
        cv2.imwrite(str(path), task.crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return path

    def close(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        self.index.flush()
