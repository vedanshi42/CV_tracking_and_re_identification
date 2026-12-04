"""Build/update the offline VLM snapshot cache from a JSON manifest."""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vlm.search import OpenClipEmbedder, SnapshotIndex

parser = argparse.ArgumentParser()
parser.add_argument("manifest", help="JSON list: snapshot_path, camera_id, timestamp, local_track_id, optional predicted_global_id")
parser.add_argument("--index", default="data/vlm_snapshot_index.json")
parser.add_argument("--allow-model-download", action="store_true")
args = parser.parse_args()
records = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
required = {"snapshot_path", "camera_id", "timestamp", "local_track_id"}
if not isinstance(records, list):
    raise SystemExit("VLM manifest must be a JSON list")
for index, record in enumerate(records):
    missing = required - set(record)
    if missing:
        raise SystemExit(f"Manifest record {index} missing: {', '.join(sorted(missing))}")
    if not Path(record["snapshot_path"]).is_file():
        print(f"Skipping missing snapshot: {record['snapshot_path']}")
index = SnapshotIndex(args.index)
embedder = None
indexed = cached = skipped = 0
for record in records:
    if not Path(record["snapshot_path"]).is_file():
        skipped += 1; continue
    if index.contains(record["snapshot_path"]):
        cached += 1; continue
    try:
        # Do not import or load OpenCLIP unless there is genuinely new work.
        if embedder is None:
            embedder = OpenClipEmbedder(allow_model_download=args.allow_model_download)
        index.add(record, embedder.image(record["snapshot_path"])); indexed += 1
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Skipping invalid snapshot {record['snapshot_path']}: {exc}"); skipped += 1
print(f"Indexed {indexed}, reused {cached}, skipped {skipped} snapshots into {args.index}")
