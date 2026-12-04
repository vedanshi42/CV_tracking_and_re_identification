"""Run a natural-language query against the VLM person-crop index."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vlm.search import OpenClipEmbedder, SnapshotIndex


def main() -> int:
    parser = argparse.ArgumentParser(description="Search indexed person crops with natural language")
    parser.add_argument("query", help="Natural-language description, e.g. 'person wearing a blue hoodie'")
    parser.add_argument("--index", default="data/vlm_snapshot_index.json")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--min-similarity", type=float, default=None, help="Optional cosine similarity threshold (e.g. 0.20 for ViT-B-32)")
    parser.add_argument("--group-by-global-id", action="store_true", help="Group matching observations by predicted Global ID")
    parser.add_argument("--model-name", default="ViT-B-32")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()

    try:
        embedder = OpenClipEmbedder(
            model_name=args.model_name,
            pretrained=args.pretrained,
            allow_model_download=args.allow_model_download,
        )
    except RuntimeError as exc:
        print(f"VLM unavailable: {exc}", file=sys.stderr)
        return 1

    index = SnapshotIndex(args.index)
    results = index.search(
        embedder.text(args.query),
        limit=args.limit,
        min_similarity=args.min_similarity,
        group_by_global_id=args.group_by_global_id,
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
