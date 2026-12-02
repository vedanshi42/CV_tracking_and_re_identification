"""Build/update the offline VLM snapshot cache from a JSON manifest."""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vlm.search import OpenClipEmbedder, SnapshotIndex

parser = argparse.ArgumentParser()
parser.add_argument("manifest", help="JSON list: snapshot_path, camera_id, timestamp, local_track_id, global_id")
parser.add_argument("--index", default="data/vlm_snapshot_index.json")
parser.add_argument("--allow-model-download", action="store_true")
args = parser.parse_args()
records = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
try:
    embedder = OpenClipEmbedder(allow_model_download=args.allow_model_download)
except RuntimeError as exc:
    raise SystemExit(f"VLM unavailable: {exc}")
index = SnapshotIndex(args.index)
for record in records:
    index.add(record, embedder.image(record["snapshot_path"]))
print(f"Indexed {len(records)} snapshots into {args.index}")
