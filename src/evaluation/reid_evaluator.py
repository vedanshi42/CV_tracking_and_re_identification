"""Isolated OSNet/Global-ID evaluation against user-supplied ground truth."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.reid import GlobalIdentityManager
from src.storage import SQLiteIdentityStore

REQUIRED_FIELDS = {"snapshot_path", "camera_id", "timestamp", "local_track_id", "ground_truth_person_id"}


def load_annotations(path: str | Path, project_root: Path) -> list[dict]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("ground_truth.json must contain a non-empty list")
    validated = []
    for index, record in enumerate(records):
        missing = REQUIRED_FIELDS - set(record)
        if missing:
            raise ValueError(f"annotation {index} is missing: {', '.join(sorted(missing))}")
        if not all(str(record[field]).strip() for field in REQUIRED_FIELDS):
            raise ValueError(f"annotation {index} has an empty required field")
        image_path = Path(record["snapshot_path"])
        image_path = image_path if image_path.is_absolute() else project_root / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"annotation {index} image is missing: {image_path}")
        try:
            timestamp = datetime.fromisoformat(str(record["timestamp"])).timestamp()
            local_track_id = int(record["local_track_id"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"annotation {index} has invalid timestamp or local_track_id") from exc
        validated.append(dict(record) | {"_path": image_path, "_timestamp": timestamp, "local_track_id": local_track_id})
    return sorted(validated, key=lambda item: (item["_timestamp"], item["camera_id"], item["local_track_id"], str(item["_path"])))


def _retrieval(embeddings: list[np.ndarray], labels: list[str]) -> dict:
    if len(embeddings) < 2:
        return {"rank_1": None, "rank_5": None, "queries": 0}
    rank_hits = {1: 0, 5: 0}
    valid_queries = 0
    rank5_queries = 0
    for index, query in enumerate(embeddings):
        candidates = sorted(((float(np.dot(query, candidate)), other) for other, candidate in enumerate(embeddings) if other != index), reverse=True)
        if not any(labels[other] == labels[index] for _, other in candidates):
            continue
        valid_queries += 1
        rank_hits[1] += any(labels[other] == labels[index] for _, other in candidates[:1])
        if len(candidates) >= 5:
            rank5_queries += 1
            rank_hits[5] += any(labels[other] == labels[index] for _, other in candidates[:5])
    return {
        "rank_1": rank_hits[1] / valid_queries if valid_queries else None,
        "rank_5": rank_hits[5] / rank5_queries if rank5_queries else None,
        "queries": valid_queries,
        "rank_5_queries": rank5_queries,
    }


def _sequential_metrics(predictions: list[dict]) -> dict:
    assigned = [row for row in predictions if row["predicted_global_id"] is not None]
    by_global = defaultdict(list)
    for row in assigned:
        by_global[row["predicted_global_id"]].append(row["ground_truth_person_id"])
    global_label = {global_id: Counter(labels).most_common(1)[0][0] for global_id, labels in by_global.items()}
    correct = sum(global_label[row["predicted_global_id"]] == row["ground_truth_person_id"] for row in assigned)
    false_merges = len(assigned) - correct
    by_truth = defaultdict(set)
    for row in assigned:
        by_truth[row["ground_truth_person_id"]].add(row["predicted_global_id"])
    splits = sum(max(0, len(ids) - 1) for ids in by_truth.values())
    return {"correct_identity_matches": correct, "false_identity_merges": false_merges, "false_identity_splits": splits, "unmatched_observations": sum(row["predicted_global_id"] is None for row in predictions), "ambiguous_decisions": sum(row["decision"] == "AMBIGUOUS" for row in predictions)}


def run_reid_evaluation(annotations: list[dict], embedder, reid_config: dict, database_path: Path) -> tuple[list[dict], dict]:
    """Run predictions without ever passing ground-truth IDs into the manager."""
    store = SQLiteIdentityStore(str(database_path))
    store.reset()
    manager = GlobalIdentityManager(
        match_threshold=reid_config.get("match_threshold", 0.85), ambiguity_margin=reid_config.get("ambiguity_margin", 0.08),
        allow_simultaneous_cross_camera=reid_config.get("allow_simultaneous_cross_camera", False),
        active_track_timeout_seconds=reid_config.get("active_track_timeout_seconds", 2.0),
        history_size=reid_config.get("gallery_history_size", 100), store=store,
        face_match_threshold=reid_config.get("face_match_threshold", 0.45), strong_match_threshold=reid_config.get("strong_match_threshold", 0.93),
        confirmation_observations=reid_config.get("confirmation_observations", 3), contradiction_threshold=reid_config.get("contradiction_threshold", 0.65),
        correction_observations=reid_config.get("correction_observations", 3), gallery_update_threshold=reid_config.get("gallery_update_threshold", 0.90),
    )
    images = []
    for record in annotations:
        image = cv2.imread(str(record["_path"]))
        if image is None or image.size == 0:
            raise ValueError(f"Could not read image: {record['_path']}")
        images.append(image)
    embeddings = embedder.embed(images)
    if len(embeddings) != len(annotations):
        raise ValueError("Embedder returned a different number of embeddings than images")
    predictions = []
    for record, embedding in zip(annotations, embeddings):
        assignment = manager.assign(record["camera_id"], record["local_track_id"], embedding, record["_timestamp"], allow_new_identity=True)
        predictions.append({"snapshot_path": record["snapshot_path"], "camera_id": record["camera_id"], "timestamp": record["timestamp"], "local_track_id": record["local_track_id"], "ground_truth_person_id": record["ground_truth_person_id"], "predicted_global_id": assignment.global_id, "decision": assignment.status, "body_similarity": assignment.similarity, "face_similarity": assignment.diagnostic.face_similarity if assignment.diagnostic else None, "ambiguity_margin": assignment.diagnostic.margin if assignment.diagnostic else None})
    metrics = {"image_retrieval": _retrieval(embeddings, [record["ground_truth_person_id"] for record in annotations]), "sequential_global_assignment": _sequential_metrics(predictions), "note": "Ground-truth labels are used only after predictions for evaluation."}
    store.close()
    return predictions, metrics


def write_evaluation_outputs(predictions: list[dict], metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions[0].keys())
        writer.writeheader(); writer.writerows(predictions)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_dir / "evaluation_summary.txt").write_text("Re-ID evaluation summary\n\nImage retrieval metrics and sequential Global-ID metrics are separate.\n" + json.dumps(metrics, indent=2), encoding="utf-8")
