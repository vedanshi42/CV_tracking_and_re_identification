"""Run an offline text query against a cached VLM snapshot index."""
import argparse, json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vlm.search import OpenClipEmbedder, SnapshotIndex

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("--index", default="data/vlm_snapshot_index.json")
parser.add_argument("--limit", type=int, default=10)
parser.add_argument("--allow-model-download", action="store_true")
args = parser.parse_args()
try:
    embedder = OpenClipEmbedder(allow_model_download=args.allow_model_download)
except RuntimeError as exc:
    raise SystemExit(f"VLM unavailable: {exc}")
print(json.dumps(SnapshotIndex(args.index).search(embedder.text(args.query), args.limit), indent=2))
