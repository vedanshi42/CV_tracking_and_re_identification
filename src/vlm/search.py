"""Optional CLIP-compatible offline person-snapshot search."""
import json
from pathlib import Path
import numpy as np


def _normalize(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    if not vector.size or not np.isfinite(vector).all() or norm == 0:
        raise ValueError("embedding must be finite and non-zero")
    return vector / norm


def cosine_rank(text_embedding, records, limit=10):
    text_embedding = _normalize(text_embedding)
    ranked = []
    for record in records:
        score = float(np.dot(text_embedding, _normalize(record["embedding"])))
        ranked.append({key: value for key, value in record.items() if key != "embedding"} | {"similarity": score})
    return sorted(ranked, key=lambda result: result["similarity"], reverse=True)[:limit]


class SnapshotIndex:
    """JSON embedding cache built offline from a caller-provided snapshot manifest."""
    def __init__(self, path):
        self.path = Path(path)
        self.records = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def add(self, metadata, embedding):
        reference = str(metadata["snapshot_path"])
        self.records = [record for record in self.records if record["snapshot_path"] != reference]
        self.records.append(dict(metadata) | {"embedding": _normalize(embedding).tolist()})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.records, indent=2), encoding="utf-8")

    def contains(self, snapshot_path):
        return any(record.get("snapshot_path") == str(snapshot_path) for record in self.records)

    def search(self, text_embedding, limit=10):
        return cosine_rank(text_embedding, self.records, limit)


class VLMQueryController:
    """Lazy board-query adapter; model construction happens only after Enter."""
    def __init__(self, index_path="data/vlm_snapshot_index.json", allow_model_download=False):
        self.index_path = Path(index_path)
        self.allow_model_download = allow_model_download
        self._embedder = None

    def query(self, text, limit=3):
        if not text.strip():
            return [], "Enter a text description first."
        if not self.index_path.exists():
            return [], f"No VLM index: {self.index_path}"
        try:
            if self._embedder is None:
                self._embedder = OpenClipEmbedder(allow_model_download=self.allow_model_download)
            return SnapshotIndex(self.index_path).search(self._embedder.text(text), limit), None
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            return [], f"VLM unavailable: {exc}"


class OpenClipEmbedder:
    """Optional runtime backend. Import/model loading occurs only on explicit use."""
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", allow_model_download=False):
        if not allow_model_download:
            raise RuntimeError("VLM model loading is opt-in. Re-run with --allow-model-download after reviewing model size/licensing.")
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError("Install optional dependency open_clip_torch to run VLM indexing/search.") from exc
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.tokenizer, self.torch = open_clip.get_tokenizer(model_name), torch
        self.model.eval()

    def text(self, query):
        with self.torch.no_grad():
            return _normalize(self.model.encode_text(self.tokenizer([query])).cpu().numpy()[0])

    def image(self, snapshot_path):
        from PIL import Image
        path = Path(snapshot_path)
        if not path.is_file():
            raise FileNotFoundError(f"Snapshot does not exist: {path}")
        with Image.open(path).convert("RGB") as image, self.torch.no_grad():
            tensor = self.preprocess(image).unsqueeze(0)
            return _normalize(self.model.encode_image(tensor).cpu().numpy()[0])
