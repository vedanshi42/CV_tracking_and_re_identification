"""CLIP/OpenCLIP semantic visual indexing and natural-language search."""

from __future__ import annotations

import logging
import json
from pathlib import Path
from threading import RLock, Thread
from typing import Any, Callable, Optional

import numpy as np

LOGGER = logging.getLogger(__name__)


def _normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not vector.size or not np.isfinite(vector).all() or norm == 0.0:
        raise ValueError("embedding must be finite and non-zero")
    return vector / norm


def cosine_rank(
    text_embedding,
    records,
    limit: int = 10,
    min_similarity: Optional[float] = None,
):
    """Rank records by cosine similarity against a normalized text embedding."""
    text_vec = _normalize(text_embedding)
    ranked = []
    for record in records:
        score = float(np.dot(text_vec, _normalize(record["embedding"])))
        if min_similarity is not None and score < min_similarity:
            continue
        ranked.append(
            {key: value for key, value in record.items() if key != "embedding"}
            | {"similarity": score}
        )
    ranked.sort(key=lambda result: result["similarity"], reverse=True)
    return ranked[:limit] if limit is not None else ranked


def _group_results_by_global_id(results: list[dict], limit: int) -> list[dict]:
    """Group matched observations by predicted Global ID while preserving unassigned crops."""
    grouped: dict[int, list[dict]] = {}
    ungrouped: list[dict] = []
    for item in results:
        gid = item.get("global_id")
        if gid is None:
            gid = item.get("predicted_global_id")
        if gid is None:
            ungrouped.append(dict(item) | {"observation_count": 1, "cameras": [item.get("camera_id")]})
        else:
            grouped.setdefault(int(gid), []).append(item)

    merged: list[dict] = list(ungrouped)
    for gid, items in grouped.items():
        items.sort(key=lambda entry: entry["similarity"], reverse=True)
        best = dict(items[0])
        cameras = sorted({str(entry.get("camera_id")) for entry in items if entry.get("camera_id")})
        timestamps = [entry.get("timestamp") for entry in items if entry.get("timestamp") is not None]
        best["global_id"] = gid
        best["observation_count"] = len(items)
        best["cameras"] = cameras
        best["latest_timestamp"] = max(timestamps) if timestamps else best.get("timestamp")
        best["observations"] = [
            {
                "snapshot_path": entry.get("snapshot_path"),
                "camera_id": entry.get("camera_id"),
                "timestamp": entry.get("timestamp"),
                "local_track_id": entry.get("local_track_id"),
                "similarity": entry.get("similarity"),
            }
            for entry in items
        ]
        merged.append(best)

    merged.sort(key=lambda entry: entry["similarity"], reverse=True)
    return merged[:limit]


class SnapshotIndex:
    """Thread-safe embedding index supporting both live automatic crops and offline manifests."""

    def __init__(
        self,
        path: str | Path,
        max_records: Optional[int] = None,
        auto_flush: bool = True,
        managed_crops_dir: Optional[str | Path] = None,
    ):
        self.path = Path(path)
        self.max_records = int(max_records) if max_records is not None and max_records > 0 else None
        self.auto_flush = bool(auto_flush)
        self.managed_crops_dir = Path(managed_crops_dir).resolve() if managed_crops_dir else None
        self._lock = RLock()
        self._dirty = False
        self._matrix: Optional[np.ndarray] = None
        if self.path.exists():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self.records: list[dict] = loaded if isinstance(loaded, list) else []
            except (OSError, json.JSONDecodeError) as exc:
                LOGGER.warning("Could not parse VLM index %s (%s); starting fresh.", self.path, exc)
                self.records = []
        else:
            self.records = []

    def add(self, metadata: dict, embedding) -> None:
        reference = str(metadata["snapshot_path"])
        normalized = _normalize(embedding).tolist()
        entry = dict(metadata) | {"embedding": normalized}
        with self._lock:
            self.records = [record for record in self.records if record.get("snapshot_path") != reference]
            self.records.append(entry)
            self._enforce_capacity_locked()
            self._matrix = None
            self._dirty = True
            if self.auto_flush:
                self.flush()

    def update_global_id(
        self,
        camera_id: str,
        local_track_id: int,
        global_id: Optional[int],
    ) -> int:
        """Update Global ID metadata on indexed crops for a given camera/local track."""
        updated = 0
        with self._lock:
            for record in self.records:
                if (
                    record.get("camera_id") == camera_id
                    and record.get("local_track_id") == int(local_track_id)
                ):
                    current_gid = record.get("global_id", record.get("predicted_global_id"))
                    if current_gid != global_id:
                        record["global_id"] = global_id
                        if "predicted_global_id" in record:
                            record["predicted_global_id"] = global_id
                        updated += 1
            if updated:
                self._dirty = True
                if self.auto_flush:
                    self.flush()
        return updated

    def contains(self, snapshot_path: str | Path) -> bool:
        target = str(snapshot_path)
        with self._lock:
            return any(record.get("snapshot_path") == target for record in self.records)

    def count(self) -> int:
        with self._lock:
            return len(self.records)

    def flush(self) -> None:
        """Atomically persist index records to disk if modified."""
        with self._lock:
            if not self._dirty and self.path.exists():
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
            tmp_path.replace(self.path)
            self._dirty = False

    def search(
        self,
        text_embedding,
        limit: int = 10,
        min_similarity: Optional[float] = None,
        group_by_global_id: bool = False,
    ) -> list[dict]:
        """Rank indexed crops using vectorized cosine similarity."""
        text_vec = _normalize(text_embedding)
        with self._lock:
            if not self.records:
                return []
            matrix = self._embedding_matrix_locked()
            scores = matrix @ text_vec
            ranked: list[dict] = []
            for record, score in zip(self.records, scores.tolist()):
                if min_similarity is not None and score < min_similarity:
                    continue
                ranked.append(
                    {key: value for key, value in record.items() if key != "embedding"}
                    | {"similarity": float(score)}
                )
        ranked.sort(key=lambda result: result["similarity"], reverse=True)
        if group_by_global_id:
            return _group_results_by_global_id(ranked, limit)
        return ranked[:limit]

    def _embedding_matrix_locked(self) -> np.ndarray:
        if self._matrix is None or self._matrix.shape[0] != len(self.records):
            vectors = [_normalize(record["embedding"]) for record in self.records]
            self._matrix = np.vstack(vectors).astype(np.float32)
        return self._matrix

    def _enforce_capacity_locked(self) -> None:
        if self.max_records is None or len(self.records) <= self.max_records:
            return
        overflow = len(self.records) - self.max_records
        evicted = self.records[:overflow]
        self.records = self.records[overflow:]
        if self.managed_crops_dir is not None:
            for record in evicted:
                raw_path = record.get("snapshot_path")
                if not raw_path:
                    continue
                try:
                    resolved = Path(raw_path).resolve()
                    if self.managed_crops_dir in resolved.parents and resolved.is_file():
                        resolved.unlink(missing_ok=True)
                except OSError:
                    pass


class VLMQueryController:
    """Lazy, non-blocking query adapter for both CLI and OpenCV monitoring board."""

    def __init__(
        self,
        index_path: str | Path = "data/vlm_snapshot_index.json",
        allow_model_download: bool = False,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: Optional[str] = None,
        similarity_threshold: float = 0.20,
        group_by_global_id: bool = True,
        shared_index: Optional[SnapshotIndex] = None,
        embedder_factory: Optional[Callable[[], Any]] = None,
    ):
        self.index_path = Path(index_path)
        self.allow_model_download = bool(allow_model_download)
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.similarity_threshold = float(similarity_threshold)
        self.group_by_global_id = bool(group_by_global_id)
        self._shared_index = shared_index
        self._embedder_factory = embedder_factory
        self._embedder = None
        self._lock = RLock()
        self._searching = False
        self._last_query = ""
        self._last_results: list[dict] = []
        self._last_error: Optional[str] = None
        self._search_seq = 0

    def _get_embedder(self):
        with self._lock:
            if self._embedder is None:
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

    def _get_index(self) -> Optional[SnapshotIndex]:
        if self._shared_index is not None:
            return self._shared_index
        if not self.index_path.exists():
            return None
        return SnapshotIndex(self.index_path)

    def query(
        self,
        text: str,
        limit: int = 5,
        min_similarity: Optional[float] = None,
        group_by_global_id: Optional[bool] = None,
    ) -> tuple[list[dict], Optional[str]]:
        if not text.strip():
            return [], "Enter a text description first."
        index = self._get_index()
        if index is None:
            return [], f"No VLM index: {self.index_path}"
        if index.count() == 0:
            return [], "No indexed person crops yet."
        threshold = self.similarity_threshold if min_similarity is None else float(min_similarity)
        grouped = self.group_by_global_id if group_by_global_id is None else bool(group_by_global_id)
        try:
            embedder = self._get_embedder()
            text_vec = embedder.text(text)
            results = index.search(
                text_vec,
                limit=limit,
                min_similarity=threshold,
                group_by_global_id=grouped,
            )
            return results, None
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            return [], f"VLM unavailable: {exc}"

    def submit_query(
        self,
        text: str,
        limit: int = 5,
        min_similarity: Optional[float] = None,
        group_by_global_id: Optional[bool] = None,
    ) -> None:
        """Execute a natural-language search asynchronously so UI/camera loop never stalls."""
        cleaned = text.strip()
        with self._lock:
            self._search_seq += 1
            seq = self._search_seq
            if not cleaned:
                self._searching = False
                self._last_query = ""
                self._last_results = []
                self._last_error = "Enter a text description first."
                return
            self._searching = True
            self._last_query = cleaned
            self._last_error = None

        def _worker():
            results, error = self.query(
                cleaned,
                limit=limit,
                min_similarity=min_similarity,
                group_by_global_id=group_by_global_id,
            )
            with self._lock:
                if seq != self._search_seq:
                    return
                self._searching = False
                self._last_results = results
                self._last_error = error

        Thread(target=_worker, name="vlm-query-worker", daemon=True).start()

    def poll_result(self) -> tuple[bool, str, list[dict], Optional[str]]:
        """Return (is_searching, last_query, results, error) without blocking."""
        with self._lock:
            return (
                self._searching,
                self._last_query,
                list(self._last_results),
                self._last_error,
            )


class OpenClipEmbedder:
    """Optional CLIP/OpenCLIP backend. Loads lazily and avoids unapproved downloads."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
        allow_model_download: bool = False,
    ):
        try:
            import open_clip
            import torch
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError(
                "Install optional dependencies open_clip_torch and pillow to run VLM indexing/search."
            ) from exc

        resolved_pretrained = self._resolve_pretrained(
            open_clip=open_clip,
            model_name=model_name,
            pretrained=pretrained,
            cache_dir=cache_dir,
            allow_model_download=allow_model_download,
        )
        self._torch = torch
        self._Image = Image
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=resolved_pretrained,
            device=self.device,
            cache_dir=cache_dir,
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self._encode_lock = RLock()

    @staticmethod
    def _resolve_pretrained(
        open_clip,
        model_name: str,
        pretrained: str,
        cache_dir: Optional[str],
        allow_model_download: bool,
    ) -> str:
        if model_name.startswith("local-dir:"):
            return pretrained
        if pretrained and Path(pretrained).is_file():
            return str(Path(pretrained))
        if allow_model_download:
            return pretrained

        # When allow_model_download is False, permit already-cached local weights only.
        cfg = open_clip.get_pretrained_cfg(model_name, pretrained)
        hf_hub = cfg.get("hf_hub", "") if cfg else ""
        if hf_hub:
            try:
                from huggingface_hub import hf_hub_download

                parts = [part for part in hf_hub.split("/") if part]
                if len(parts) >= 2:
                    repo_id = f"{parts[0]}/{parts[1]}"
                    filename = "/".join(parts[2:])
                else:
                    repo_id, filename = hf_hub, ""
                candidates = [filename] if filename else ["open_clip_model.safetensors", "open_clip_pytorch_model.bin"]
                for candidate in candidates:
                    try:
                        cached = hf_hub_download(
                            repo_id=repo_id,
                            filename=candidate,
                            cache_dir=cache_dir,
                            local_files_only=True,
                        )
                        if cached and Path(cached).is_file():
                            return cached
                    except Exception:
                        continue
            except ImportError:
                pass

        url = cfg.get("url", "") if cfg else ""
        if url:
            clip_cache = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "clip"
            cached_url_file = clip_cache / Path(url).name
            if cached_url_file.is_file():
                return str(cached_url_file)

        raise RuntimeError(
            "VLM weights are not cached locally and allow_model_download is false. "
            "Set vlm.allow_model_download: true in configs/default.yaml or pass --allow-model-download "
            "after reviewing model size/licensing."
        )

    def text(self, query: str) -> np.ndarray:
        with self._encode_lock, self._torch.inference_mode():
            tokens = self.tokenizer([query]).to(self.device)
            features = self.model.encode_text(tokens)
            return _normalize(features[0].detach().cpu().numpy())

    def encode_bgr(self, bgr_crop: np.ndarray) -> np.ndarray:
        """Encode an in-memory OpenCV BGR crop directly without disk re-reads."""
        if bgr_crop is None or not isinstance(bgr_crop, np.ndarray) or bgr_crop.size == 0:
            raise ValueError("encode_bgr requires a non-empty BGR crop")
        rgb = bgr_crop[:, :, ::-1]
        pil_image = self._Image.fromarray(rgb)
        with self._encode_lock, self._torch.inference_mode():
            tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            features = self.model.encode_image(tensor)
            return _normalize(features[0].detach().cpu().numpy())

    def image(self, snapshot_path: str | Path) -> np.ndarray:
        path = Path(snapshot_path)
        if not path.is_file():
            raise FileNotFoundError(f"Snapshot does not exist: {path}")
        with self._Image.open(path).convert("RGB") as image:
            with self._encode_lock, self._torch.inference_mode():
                tensor = self.preprocess(image).unsqueeze(0).to(self.device)
                features = self.model.encode_image(tensor)
                return _normalize(features[0].detach().cpu().numpy())
