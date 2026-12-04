"""Offline evaluation must be deterministic and isolated from the live gallery."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.evaluation.reid_evaluator import load_annotations, run_reid_evaluation
from src.reid import GlobalIdentityManager
from src.storage import SQLiteIdentityStore


class FakeEmbedder:
    def embed(self, images):
        # The image colour intentionally selects a deterministic, normalized vector.
        return [np.array([1.0, 0.0], dtype=np.float32) if image[0, 0, 0] < 100 else np.array([0.0, 1.0], dtype=np.float32) for image in images]


class ReIDEvaluationTests(unittest.TestCase):
    def _annotations(self, labels=("GT_A", "GT_A", "GT_B")):
        return [
            {
                "snapshot_path": "data/samples/reid_evaluation/images/.gitkeep", "camera_id": f"camera_{index}",
                "timestamp": f"2026-12-02T11:30:0{index}", "local_track_id": index,
                "ground_truth_person_id": label,
                "_path": Path("data/samples/reid_evaluation/images/.gitkeep"),
                "_timestamp": 1_733_138_600.0 + index,
            }
            for index, label in enumerate(labels, start=1)
        ]

    def test_validation_requires_all_fields_and_existing_images(self):
        manifest = Path("data/samples/reid_evaluation/ground_truth.json")
        with patch("src.evaluation.reid_evaluator.json.loads", return_value=[{"camera_id": "a"}]):
            with self.assertRaises(ValueError):
                load_annotations(manifest, Path.cwd())

    def test_predictions_are_isolated_and_ground_truth_does_not_guide_matching(self):
        annotations = self._annotations()
        production = Path("data/.reid_evaluation_production_test.db")
        evaluation = Path("data/.reid_evaluation_isolated_test.db")
        evaluation_2 = Path("data/.reid_evaluation_isolated_2_test.db")
        for path in (production, evaluation, evaluation_2):
            if path.exists(): path.unlink()
        try:
            production_store = SQLiteIdentityStore(production)
            production_manager = GlobalIdentityManager(store=production_store)
            production_manager.assign("live", 1, np.array([1.0, 0.0]), timestamp=1)
            production_store.close()
            config = {"match_threshold": 0.85, "strong_match_threshold": 0.93, "allow_simultaneous_cross_camera": True}
            frames = [np.full((20, 20, 3), value, dtype=np.uint8) for value in (0, 0, 255)]
            with patch("src.evaluation.reid_evaluator.cv2.imread", side_effect=frames):
                predictions, metrics = run_reid_evaluation(annotations, FakeEmbedder(), config, evaluation)
            self.assertEqual([row["predicted_global_id"] for row in predictions], [1, 1, 2])
            self.assertEqual(metrics["image_retrieval"]["rank_1"], 1.0)
            self.assertEqual(metrics["sequential_global_assignment"]["false_identity_merges"], 0)
            production_store = SQLiteIdentityStore(production)
            self.assertEqual(len(production_store.load_identities()), 1)
            production_store.close()
            relabelled = [dict(row) | {"ground_truth_person_id": f"changed_{index}"} for index, row in enumerate(annotations)]
            with patch("src.evaluation.reid_evaluator.cv2.imread", side_effect=frames):
                predictions_after_relabel, _ = run_reid_evaluation(relabelled, FakeEmbedder(), config, evaluation_2)
            self.assertEqual([row["predicted_global_id"] for row in predictions_after_relabel], [1, 1, 2])
        finally:
            for path in (production, evaluation, evaluation_2):
                if path.exists(): path.unlink()


if __name__ == "__main__":
    unittest.main()
