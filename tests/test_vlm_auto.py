"""Tests for automatic VLM crop extraction, bounded async indexing, and search."""

import shutil
from threading import Event
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.detection.detector import Detection
from src.input.multi_camera_source import MultiCameraSource
from src.input.video_source import VideoMetadata, VideoSource
from src.pipeline.cv_person_detection_pipeline import CVPersonDetectionPipeline
from src.reid import GlobalIdentityManager, ReIDService, TrackEmbeddingAggregator
from src.tracking.tracker import TrackedObject
from src.vlm import (
    AutoVLMIndexer,
    OpenClipEmbedder,
    SnapshotIndex,
    VLMQueryController,
    assess_crop_quality,
)


class _FakeClipEmbedder:
    def __init__(self, delay_seconds: float = 0.0):
        self.delay_seconds = delay_seconds
        self.image_calls = 0
        self.text_calls = 0

    def encode_bgr(self, bgr_crop: np.ndarray) -> np.ndarray:
        if self.delay_seconds:
            time.sleep(self.delay_seconds)
        self.image_calls += 1
        # Encode dominant blue vs green channel so tests can query deterministically.
        b_mean = float(bgr_crop[:, :, 0].mean())
        g_mean = float(bgr_crop[:, :, 1].mean())
        vec = np.array([b_mean, g_mean, 1.0], dtype=np.float32)
        return vec / np.linalg.norm(vec)

    def text(self, query: str) -> np.ndarray:
        self.text_calls += 1
        q = query.lower()
        if "blue" in q:
            vec = np.array([1.0, 0.0, 0.1], dtype=np.float32)
        elif "green" in q:
            vec = np.array([0.0, 1.0, 0.1], dtype=np.float32)
        else:
            vec = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return vec / np.linalg.norm(vec)


class _FakeDetector:
    def detect(self, frame: np.ndarray):
        return [Detection((20.0, 10.0, 90.0, 160.0), 0.92, 0, "person")]


class _FakeTracker:
    def __init__(self, config):
        pass

    def update(self, detections, frame):
        return [TrackedObject(det.bbox, idx + 1, det.confidence) for idx, det in enumerate(detections)]


class _FakeOSNet:
    def embed(self, crops):
        return [np.array([1.0, 0.0], dtype=np.float32) for _ in crops]


class _MemoryVideoSource(VideoSource):
    def __init__(self, frames):
        self.frames = list(frames)
        self.metadata = VideoMetadata(fps=30.0, width=160, height=180, frame_count=len(frames))
        self.opened = False

    def open(self):
        self.opened = True

    def read(self):
        return self.frames.pop(0) if self.frames else None

    def release(self):
        self.opened = False


def _textured_person_frame(color_bgr=(220, 40, 30), shift=0):
    frame = np.full((180, 160, 3), 30, dtype=np.uint8)
    # Draw textured region inside (20, 10, 90, 160) so Laplacian variance passes blur filter.
    cv2.rectangle(frame, (22 + shift, 14), (88 + shift, 155), color_bgr, -1)
    for y in range(20, 150, 12):
        cv2.line(frame, (25 + shift, y), (85 + shift, y + 4), (245, 245, 245), 2)
    return frame


class AutoVLMTests(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("data/.vlm_auto_test")
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
        self.test_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_crop_quality_filters_blurry_small_and_low_conf_crops(self):
        sharp = _textured_person_frame()
        blurry = np.full((180, 160, 3), 120, dtype=np.uint8)

        self.assertIsNotNone(assess_crop_quality(sharp, (20, 10, 90, 160), 0.9))
        self.assertIsNone(assess_crop_quality(sharp, (20, 10, 90, 160), 0.2, min_confidence=0.5))
        self.assertIsNone(assess_crop_quality(sharp, (20, 10, 40, 50), 0.9, min_width=48, min_height=80))
        self.assertIsNone(assess_crop_quality(blurry, (20, 10, 90, 160), 0.9, min_blur_variance=25.0))

    def test_auto_indexer_suppresses_duplicates_syncs_global_id_and_searches(self):
        index = SnapshotIndex(self.test_dir / "index.json", max_records=10, auto_flush=False, managed_crops_dir=self.test_dir / "crops")
        fake_clip = _FakeClipEmbedder()
        indexer = AutoVLMIndexer(
            index=index,
            crops_dir=self.test_dir / "crops",
            sample_interval_frames=1,
            min_interval_seconds=0.0,
            duplicate_similarity_threshold=0.97,
            embedder_factory=lambda: fake_clip,
        )
        blue_frame = _textured_person_frame((230, 30, 20))
        green_frame = _textured_person_frame((20, 230, 30))

        # Same appearance twice on track 1 -> second should be duplicate-suppressed.
        queued_1 = indexer.process_tracks("cam_a", blue_frame, [TrackedObject((20, 10, 90, 160), 1, 0.9)], {}, 1, 100.0)
        queued_dup = indexer.process_tracks("cam_a", blue_frame, [TrackedObject((20, 10, 90, 160), 1, 0.9)], {}, 2, 100.2)
        # Different person on cam_b track 2 -> indexed.
        queued_2 = indexer.process_tracks("cam_b", green_frame, [TrackedObject((20, 10, 90, 160), 2, 0.9)], {2: 7}, 1, 100.5)

        self.assertEqual(queued_1, 1)
        self.assertEqual(queued_dup, 0)
        self.assertEqual(indexer.duplicate_count, 1)
        self.assertEqual(queued_2, 1)

        # Wait briefly for background worker, then sync Global ID 42 onto cam_a track 1.
        indexer.close(timeout=3.0)
        indexer.sync_global_ids("cam_a", {1: 42})
        index.flush()

        self.assertEqual(index.count(), 2)
        controller = VLMQueryController(
            index_path=self.test_dir / "index.json",
            similarity_threshold=0.5,
            group_by_global_id=True,
            shared_index=index,
            embedder_factory=lambda: fake_clip,
        )
        blue_results, err = controller.query("person wearing a blue hoodie")
        self.assertIsNone(err)
        self.assertEqual(len(blue_results), 1)
        self.assertEqual(blue_results[0]["global_id"], 42)
        self.assertEqual(blue_results[0]["camera_id"], "cam_a")

        # Async non-blocking query check
        controller.submit_query("person in green sweater")
        deadline = time.time() + 2.0
        while time.time() < deadline:
            searching, _, res, q_err = controller.poll_result()
            if not searching and (res or q_err):
                break
            time.sleep(0.02)
        self.assertIsNone(q_err)
        self.assertEqual(res[0]["global_id"], 7)

    def test_snapshot_index_eviction_and_global_id_grouping(self):
        crops_dir = self.test_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        index = SnapshotIndex(self.test_dir / "cap.json", max_records=2, auto_flush=False, managed_crops_dir=crops_dir)
        for i in range(3):
            p = crops_dir / f"c{i}.jpg"
            p.write_bytes(b"img")
            index.add({"snapshot_path": str(p), "camera_id": f"cam_{i}", "timestamp": i, "local_track_id": 1, "global_id": 5}, [1.0, 0.0])
        self.assertEqual(index.count(), 2)
        self.assertFalse((crops_dir / "c0.jpg").exists())
        grouped = index.search([1.0, 0.0], limit=5, min_similarity=0.5, group_by_global_id=True)
        self.assertEqual(len(grouped), 1)
        self.assertEqual(grouped[0]["global_id"], 5)
        self.assertEqual(grouped[0]["observation_count"], 2)

    def test_auto_indexer_never_blocks_when_queue_is_full(self):
        gate = Event()

        class _SlowEmbedder(_FakeClipEmbedder):
            def encode_bgr(self, bgr_crop):
                gate.wait(timeout=2.0)
                return super().encode_bgr(bgr_crop)

        index = SnapshotIndex(self.test_dir / "full.json", auto_flush=False)
        indexer = AutoVLMIndexer(
            index=index,
            crops_dir=self.test_dir / "crops",
            sample_interval_frames=1,
            min_interval_seconds=0.0,
            duplicate_similarity_threshold=1.1,
            max_queue_size=1,
            embedder_factory=lambda: _SlowEmbedder(),
        )
        frame = _textured_person_frame()
        t0 = time.perf_counter()
        for idx in range(1, 6):
            indexer.process_tracks("cam", frame, [TrackedObject((20, 10, 90, 160), idx, 0.9)], {}, 1, float(idx))
        elapsed = time.perf_counter() - t0
        gate.set()
        indexer.close(timeout=3.0)
        self.assertLess(elapsed, 1.0)
        self.assertGreaterEqual(indexer.dropped_count, 1)

    def test_openclip_embedder_refuses_uncached_download_without_permission(self):
        empty_cache = self.test_dir / "empty_cache"
        empty_cache.mkdir(parents=True, exist_ok=True)
        with self.assertRaisesRegex(RuntimeError, "allow_model_download"):
            OpenClipEmbedder(
                model_name="ViT-B-32",
                pretrained="laion2b_s34b_b79k",
                cache_dir=str(empty_cache),
                allow_model_download=False,
            )

    def test_pipeline_end_to_end_auto_vlm_and_dashboard_render(self):
        fake_clip = _FakeClipEmbedder()
        frames_a = [_textured_person_frame((230, 30, 20)), _textured_person_frame((230, 30, 20), shift=2)]
        frames_b = [_textured_person_frame((230, 30, 20)), _textured_person_frame((230, 30, 20), shift=2)]
        source = MultiCameraSource({"cam_a": _MemoryVideoSource(frames_a), "cam_b": _MemoryVideoSource(frames_b)})
        reid_service = ReIDService(
            embedder=_FakeOSNet(),
            aggregator=TrackEmbeddingAggregator(update_interval=1),
            identity_manager=GlobalIdentityManager(match_threshold=0.8, allow_simultaneous_cross_camera=True),
            min_track_embeddings=1,
            new_identity_min_embeddings=1,
        )
        index = SnapshotIndex(self.test_dir / "e2e.json", auto_flush=False, managed_crops_dir=self.test_dir / "crops")
        indexer = AutoVLMIndexer(
            index=index,
            crops_dir=self.test_dir / "crops",
            sample_interval_frames=1,
            min_interval_seconds=0.0,
            embedder_factory=lambda: fake_clip,
        )
        controller = VLMQueryController(
            index_path=self.test_dir / "e2e.json",
            similarity_threshold=0.2,
            group_by_global_id=True,
            shared_index=index,
            embedder_factory=lambda: fake_clip,
        )
        pipeline = CVPersonDetectionPipeline(
            source=source,
            detector=_FakeDetector(),
            tracking_enabled=True,
            display=False,
            save_output=False,
            tracker_factory=_FakeTracker,
            reid_service=reid_service,
            vlm_controller=controller,
            vlm_indexer=indexer,
        )
        totals = pipeline.run()
        self.assertEqual(totals, {"cam_a": 2, "cam_b": 2})
        self.assertGreaterEqual(index.count(), 1)
        results, err = controller.query("blue hoodie")
        self.assertIsNone(err)
        self.assertEqual(results[0]["global_id"], 1)
        board = pipeline._compose_dashboard({"cam_a": frames_a[0] if frames_a else _textured_person_frame()})
        self.assertEqual(board.ndim, 3)


if __name__ == "__main__":
    unittest.main()
