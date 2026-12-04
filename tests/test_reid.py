"""Re-ID units using deterministic embeddings; no model download is required."""

import unittest
from pathlib import Path

import numpy as np

from src.reid.crop import extract_person_crop
from src.reid.embedding_aggregator import TrackEmbeddingAggregator, normalize_embedding
from src.reid.global_identity_manager import GlobalIdentityManager
from src.reid.service import ReIDService
from src.storage.identity_store import SQLiteIdentityStore
from src.tracking.tracker import TrackedObject


class FakeEmbedder:
    def __init__(self, embeddings):
        self.embeddings = list(embeddings)
        self.calls = []

    def embed(self, crops):
        self.calls.append(len(crops))
        return [self.embeddings.pop(0) for _ in crops]


class ReIDTests(unittest.TestCase):
    def test_strong_initial_match_is_confirmed_and_updates_gallery(self):
        manager = GlobalIdentityManager(match_threshold=0.8, strong_match_threshold=0.9, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        matched = manager.assign("cam_b", 1, np.array([0.98, 0.20]), timestamp=2.0)
        self.assertEqual(matched.lifecycle, "confirmed")
        self.assertTrue(matched.gallery_updated)
        self.assertEqual(matched.global_id, first.global_id)

    def test_weak_initial_match_is_provisional_without_gallery_update(self):
        manager = GlobalIdentityManager(match_threshold=0.8, strong_match_threshold=0.95, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        before = manager.identities[first.global_id].embedding.copy()
        matched = manager.assign("cam_b", 1, np.array([0.85, 0.53]), timestamp=2.0)
        self.assertEqual(matched.lifecycle, "provisional")
        self.assertFalse(matched.gallery_updated)
        np.testing.assert_allclose(manager.identities[first.global_id].embedding, before)

    def test_single_contradiction_quarantines_without_switching_or_gallery_update(self):
        manager = GlobalIdentityManager(match_threshold=0.8, strong_match_threshold=0.9, contradiction_threshold=0.7, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        second = manager.assign("cam_b", 1, np.array([0.0, 1.0]), timestamp=2.0)
        assigned = manager.assign("cam_c", 1, np.array([1.0, 0.0]), timestamp=3.0)
        before = manager.identities[first.global_id].embedding.copy()
        suspicious = manager.assign("cam_c", 1, np.array([0.0, 1.0]), timestamp=4.0)
        self.assertEqual(assigned.global_id, first.global_id)
        self.assertEqual(suspicious.status, "SUSPICIOUS_ASSIGNMENT")
        self.assertEqual(suspicious.lifecycle, "suspicious")
        self.assertFalse(suspicious.gallery_updated)
        self.assertEqual(manager.local_to_global[("cam_c", 1)], first.global_id)
        self.assertNotEqual(second.global_id, first.global_id)
        np.testing.assert_allclose(manager.identities[first.global_id].embedding, before)

    def test_repeated_contradictions_correct_to_strong_alternative(self):
        manager = GlobalIdentityManager(match_threshold=0.8, strong_match_threshold=0.9, contradiction_threshold=0.7, correction_observations=3, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        second = manager.assign("cam_b", 1, np.array([0.0, 1.0]), timestamp=2.0)
        manager.assign("cam_c", 1, np.array([1.0, 0.0]), timestamp=3.0)
        manager.assign("cam_c", 1, np.array([0.0, 1.0]), timestamp=4.0)
        manager.assign("cam_c", 1, np.array([0.0, 1.0]), timestamp=5.0)
        corrected = manager.assign("cam_c", 1, np.array([0.0, 1.0]), timestamp=6.0)
        self.assertEqual(corrected.status, "IDENTITY_CORRECTED")
        self.assertEqual(corrected.global_id, second.global_id)
        self.assertNotEqual(corrected.global_id, first.global_id)

    def test_repeated_strong_evidence_recovers_a_suspicious_assignment(self):
        manager = GlobalIdentityManager(match_threshold=0.8, strong_match_threshold=0.9, contradiction_threshold=0.7, confirmation_observations=3, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        manager.assign("cam_b", 1, np.array([0.0, 1.0]), timestamp=2.0)
        manager.assign("cam_c", 1, np.array([1.0, 0.0]), timestamp=3.0)
        manager.assign("cam_c", 1, np.array([0.0, 1.0]), timestamp=4.0)
        manager.assign("cam_c", 1, np.array([1.0, 0.0]), timestamp=5.0)
        manager.assign("cam_c", 1, np.array([1.0, 0.0]), timestamp=6.0)
        recovered = manager.assign("cam_c", 1, np.array([1.0, 0.0]), timestamp=7.0)
        self.assertEqual(recovered.status, "ASSIGNMENT_RECOVERED")
        self.assertEqual(recovered.global_id, first.global_id)
        self.assertEqual(recovered.lifecycle, "confirmed")

    def test_lifecycle_event_persists_with_sqlite(self):
        database_path = Path("data/.identity_store_test.db")
        if database_path.exists():
            database_path.unlink()
        try:
            store = SQLiteIdentityStore(database_path)
            manager = GlobalIdentityManager(store=store, allow_simultaneous_cross_camera=True)
            manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
            count = store.connection.execute("SELECT COUNT(*) FROM assignment_events").fetchone()[0]
            self.assertGreaterEqual(count, 1)
            store.close()
        finally:
            if database_path.exists():
                database_path.unlink()

    def test_crop_clips_to_image_boundaries(self):
        frame = np.zeros((100, 80, 3), dtype=np.uint8)
        crop = extract_person_crop(frame, (-10, 10, 50, 150), min_width=10, min_height=10)
        self.assertEqual(crop.shape, (90, 50, 3))

    def test_crop_rejects_invalid_or_small_boxes(self):
        frame = np.zeros((100, 80, 3), dtype=np.uint8)
        self.assertIsNone(extract_person_crop(frame, (30, 40, 20, 60)))
        self.assertIsNone(extract_person_crop(frame, (1, 1, 10, 10), min_width=16, min_height=32))

    def test_embedding_normalization_and_aggregation(self):
        aggregator = TrackEmbeddingAggregator(history_size=3, update_interval=5)
        representative = aggregator.add("cam_a", 1, 1, np.array([3, 4], dtype=np.float32))
        representative = aggregator.add("cam_a", 1, 6, np.array([1, 0], dtype=np.float32))

        self.assertAlmostEqual(float(np.linalg.norm(normalize_embedding(np.array([3, 4])))), 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(representative)), 1.0, places=6)
        self.assertEqual(aggregator.count("cam_a", 1), 2)
        self.assertFalse(aggregator.should_sample("cam_a", 1, 9))
        self.assertTrue(aggregator.should_sample("cam_a", 1, 11))

    def test_cosine_matching_creates_then_matches_global_identity(self):
        manager = GlobalIdentityManager(match_threshold=0.8, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 3, np.array([1.0, 0.0]), timestamp=1.0)
        second = manager.assign("cam_b", 1, np.array([0.99, 0.01]), timestamp=2.0)

        self.assertEqual(first.status, "NEW_IDENTITY")
        self.assertEqual(second.status, "MATCH")
        self.assertEqual(second.global_id, first.global_id)
        self.assertEqual(manager.global_id_for("cam_a", 3), manager.global_id_for("cam_b", 1))
        self.assertEqual(manager.identities[first.global_id].camera_ids, {"cam_a", "cam_b"})

    def test_low_similarity_creates_a_new_identity(self):
        manager = GlobalIdentityManager(match_threshold=0.8, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        second = manager.assign("cam_b", 1, np.array([0.0, 1.0]), timestamp=2.0)

        self.assertEqual(second.status, "NEW_IDENTITY")
        self.assertNotEqual(first.global_id, second.global_id)

    def test_reliable_face_evidence_matches_when_body_appearance_is_weak(self):
        manager = GlobalIdentityManager(match_threshold=0.9, face_match_threshold=0.8, allow_simultaneous_cross_camera=True)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), face_embedding=np.array([0.0, 1.0]), timestamp=1.0)
        matched = manager.assign("cam_b", 2, np.array([0.0, 1.0]), face_embedding=np.array([0.0, 1.0]), timestamp=2.0)
        self.assertEqual(matched.status, "FACE_MATCH")
        self.assertEqual(matched.global_id, first.global_id)

    def test_conflicting_face_and_body_evidence_is_deferred(self):
        manager = GlobalIdentityManager(match_threshold=0.8, face_match_threshold=0.8, allow_simultaneous_cross_camera=True)
        manager.assign("cam_a", 1, np.array([1.0, 0.0]), face_embedding=np.array([1.0, 0.0]), timestamp=1.0)
        manager.assign("cam_b", 1, np.array([0.0, 1.0]), face_embedding=np.array([0.0, 1.0]), timestamp=2.0)
        result = manager.assign("cam_c", 1, np.array([1.0, 0.0]), face_embedding=np.array([0.0, 1.0]), timestamp=3.0)
        self.assertEqual(result.status, "FACE_BODY_CONFLICT")
        self.assertIsNone(result.global_id)

    def test_ambiguous_match_is_left_unassigned(self):
        manager = GlobalIdentityManager(
            match_threshold=0.7,
            ambiguity_margin=0.05,
            allow_simultaneous_cross_camera=True,
        )
        manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        manager.assign("cam_b", 1, np.array([0.0, 1.0]), timestamp=2.0)
        result = manager.assign("cam_c", 1, np.array([1.0, 1.0]), timestamp=3.0)

        self.assertEqual(result.status, "AMBIGUOUS")
        self.assertIsNone(result.global_id)
        self.assertIsNone(manager.global_id_for("cam_c", 1))

    def test_simultaneous_cross_camera_conflict_is_not_forced(self):
        manager = GlobalIdentityManager(match_threshold=0.8, active_track_timeout_seconds=10.0)
        first = manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        conflicting = manager.assign("cam_b", 1, np.array([1.0, 0.0]), timestamp=2.0)

        self.assertEqual(first.status, "NEW_IDENTITY")
        self.assertEqual(conflicting.status, "ACTIVE_IDENTITY_CONFLICT")
        self.assertIsNone(conflicting.global_id)

    def test_service_uses_crops_and_persists_known_global_identity(self):
        frame = np.zeros((80, 60, 3), dtype=np.uint8)
        track = TrackedObject((5, 5, 45, 70), track_id=9, confidence=0.9)
        embedder = FakeEmbedder([np.array([1.0, 0.0]), np.array([1.0, 0.0])])
        service = ReIDService(
            embedder=embedder,
            aggregator=TrackEmbeddingAggregator(update_interval=1),
            identity_manager=GlobalIdentityManager(match_threshold=0.8),
            min_track_embeddings=1,
            new_identity_min_embeddings=1,
        )

        ids = service.identify("cam_a", frame, [track], frame_sequence=1, timestamp=1.0)
        known_ids = service.identify("cam_a", frame, [track], frame_sequence=2, timestamp=2.0)

        self.assertEqual(ids, {9: 1})
        self.assertEqual(known_ids, {9: 1})
        self.assertEqual(embedder.calls, [1, 1])

    def test_identity_decision_is_deferred_until_new_identity_evidence_is_ready(self):
        manager = GlobalIdentityManager(match_threshold=0.9, allow_simultaneous_cross_camera=True)
        manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        deferred = manager.assign(
            "cam_b", 1, np.array([0.0, 1.0]), timestamp=2.0, allow_new_identity=False
        )
        created = manager.assign(
            "cam_b", 1, np.array([0.0, 1.0]), timestamp=3.0, allow_new_identity=True
        )

        self.assertEqual(deferred.status, "MATCH_DEFERRED")
        self.assertIsNone(deferred.global_id)
        self.assertEqual(created.status, "NEW_IDENTITY")

    def test_identity_store_restores_gallery_and_sequence(self):
        database_path = Path("data/.identity_store_test.db")
        if database_path.exists():
            database_path.unlink()
        try:
            first_store = SQLiteIdentityStore(database_path)
            first_manager = GlobalIdentityManager(store=first_store, allow_simultaneous_cross_camera=True)
            first = first_manager.assign("cam_a", 4, np.array([1.0, 0.0]), timestamp=1.0)
            first_store.close()

            restored_store = SQLiteIdentityStore(database_path)
            restored_manager = GlobalIdentityManager(store=restored_store, allow_simultaneous_cross_camera=True)
            matched = restored_manager.assign("cam_b", 2, np.array([1.0, 0.0]), timestamp=2.0)
            created = restored_manager.assign("cam_c", 1, np.array([0.0, 1.0]), timestamp=3.0)
            restored_store.close()
            self.assertEqual(matched.global_id, first.global_id)
            self.assertEqual(created.global_id, first.global_id + 1)
        finally:
            if database_path.exists():
                database_path.unlink()

    def test_restart_does_not_reuse_old_local_track_mapping(self):
        database_path = Path("data/.identity_store_test.db")
        if database_path.exists():
            database_path.unlink()
        try:
            first_store = SQLiteIdentityStore(database_path)
            first_manager = GlobalIdentityManager(store=first_store, match_threshold=0.95)
            first = first_manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
            first_store.close()

            restored_store = SQLiteIdentityStore(database_path)
            restored_manager = GlobalIdentityManager(store=restored_store, match_threshold=0.95)
            second = restored_manager.assign("cam_a", 1, np.array([0.0, 1.0]), timestamp=2.0)
            restored_store.close()
            self.assertEqual(second.status, "NEW_IDENTITY")
            self.assertNotEqual(second.global_id, first.global_id)
        finally:
            if database_path.exists():
                database_path.unlink()

    def test_identity_store_reset_clears_gallery(self):
        database_path = Path("data/.identity_store_test.db")
        if database_path.exists():
            database_path.unlink()
        try:
            store = SQLiteIdentityStore(database_path)
            manager = GlobalIdentityManager(store=store)
            manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
            manager.reset()
            self.assertEqual(manager.identities, {})
            self.assertEqual(store.load_identities(), [])
            store.close()
        finally:
            if database_path.exists():
                database_path.unlink()

    def test_provisional_match_is_not_exposed_by_global_id_for(self):
        manager = GlobalIdentityManager(match_threshold=0.8, strong_match_threshold=0.95, allow_simultaneous_cross_camera=True)
        manager.assign("cam_a", 1, np.array([1.0, 0.0]), timestamp=1.0)
        provisional = manager.assign("cam_b", 2, np.array([0.85, 0.53]), timestamp=2.0)
        self.assertEqual(provisional.lifecycle, "provisional")
        self.assertIsNone(provisional.global_id)
        self.assertIsNone(manager.global_id_for("cam_b", 2))

    def test_face_match_respects_topology_and_logs_conflict_face_similarity(self):
        from src.geometry import CameraTopology

        topology = CameraTopology([
            {"from_camera": "cam_a", "to_camera": "cam_b", "min_seconds": 5.0, "max_seconds": 30.0}
        ])
        manager = GlobalIdentityManager(
            match_threshold=0.9,
            face_match_threshold=0.8,
            allow_simultaneous_cross_camera=True,
            transition_validator=topology,
        )
        manager.assign("cam_a", 1, np.array([1.0, 0.0]), face_embedding=np.array([1.0, 0.0]), timestamp=10.0)
        blocked = manager.assign("cam_b", 1, np.array([0.0, 1.0]), face_embedding=np.array([1.0, 0.0]), timestamp=11.0)
        self.assertEqual(blocked.status, "TOPOLOGY_CONFLICT")
        self.assertIsNone(blocked.global_id)

        manager.assign("cam_c", 1, np.array([0.0, 1.0]), face_embedding=np.array([0.0, 1.0]), timestamp=12.0)
        conflict = manager.assign("cam_d", 1, np.array([1.0, 0.0]), face_embedding=np.array([0.0, 1.0]), timestamp=20.0)
        self.assertEqual(conflict.status, "FACE_BODY_CONFLICT")
        self.assertTrue(conflict.diagnostic.face_available)
        self.assertIsNotNone(conflict.diagnostic.face_similarity)


if __name__ == "__main__":
    unittest.main()
