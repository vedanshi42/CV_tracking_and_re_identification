"""Evaluate a labelled CSV and save JSON/CSV summaries."""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import counting_errors, reid_summary, retrieval_accuracy

parser = argparse.ArgumentParser()
parser.add_argument("csv_path")
parser.add_argument("--output", default="outputs/logs/evaluation_summary.json")
args = parser.parse_args()
with Path(args.csv_path).open(newline="", encoding="utf-8") as handle:
    rows = list(csv.DictReader(line for line in handle if not line.lstrip().startswith("#")))
counts = [row for row in rows if row.get("predicted_count") not in (None, "") and row.get("actual_count") not in (None, "")]
summary = {"reid": reid_summary(rows), "retrieval": retrieval_accuracy([row for row in rows if row.get("query_id")]), "counting": counting_errors([float(row["predicted_count"]) for row in counts], [float(row["actual_count"]) for row in counts]), "tracking": "unavailable unless frame-level GT track associations are supplied", "fps": "read production logs/FPSMeter output"}
target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True); target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
