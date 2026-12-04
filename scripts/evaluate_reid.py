"""Evaluate user-supplied person crops without touching the production gallery."""
import argparse, sys, yaml
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.evaluation.reid_evaluator import load_annotations, run_reid_evaluation, write_evaluation_outputs
from src.reid import OSNetEmbedder

parser = argparse.ArgumentParser()
parser.add_argument("--ground-truth", default="data/samples/reid_evaluation/ground_truth.json")
args = parser.parse_args()
config = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")) or {}
reid = config["reid"]
annotations = load_annotations(ROOT / args.ground_truth, ROOT)
model_path = ROOT / reid["model_path"]
embedder = OSNetEmbedder(str(model_path), reid.get("device"), reid.get("model_name", "osnet_x0_25"), reid.get("num_classes", 751), reid.get("batch_size", 16))
predictions, metrics = run_reid_evaluation(annotations, embedder, reid, ROOT / "outputs" / "evaluation" / "evaluation_identity_gallery.db")
write_evaluation_outputs(predictions, metrics, ROOT / "outputs" / "evaluation")
print(metrics)
