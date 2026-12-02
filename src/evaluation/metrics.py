"""Small reproducible metrics for labelled offline evaluation data."""
import math
from collections import defaultdict


def counting_errors(predicted, actual):
    if len(predicted) != len(actual) or not actual:
        return {"mae": None, "rmse": None, "samples": 0}
    errors = [float(p) - float(a) for p, a in zip(predicted, actual)]
    return {"mae": sum(abs(value) for value in errors) / len(errors), "rmse": math.sqrt(sum(value * value for value in errors) / len(errors)), "samples": len(errors)}


def retrieval_accuracy(rows, ranks=(1, 5)):
    """Rows require query_id, candidate_id, score, and ground_truth_id."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["query_id"]].append(row)
    result = {f"rank_{rank}": None for rank in ranks}
    if not grouped:
        return result
    hits = {rank: 0 for rank in ranks}
    for candidates in grouped.values():
        ranked = sorted(candidates, key=lambda row: float(row["score"]), reverse=True)
        truth = ranked[0]["ground_truth_id"]
        for rank in ranks:
            hits[rank] += any(row["candidate_id"] == truth for row in ranked[:rank])
    return {f"rank_{rank}": hits[rank] / len(grouped) for rank in ranks}


def reid_summary(rows):
    """Summarize labelled identity decisions; missing ground truth stays unavailable."""
    labelled = [row for row in rows if row.get("ground_truth_id") not in (None, "")]
    if not labelled:
        return {"correct_matches": None, "false_merges": None, "false_splits": None, "unmatched": None, "ambiguous": sum(row.get("decision") == "AMBIGUOUS" for row in rows)}
    correct = sum(row.get("global_id") == row.get("ground_truth_id") for row in labelled)
    merges = sum(row.get("global_id") not in (None, "") and row.get("global_id") != row.get("ground_truth_id") for row in labelled)
    unmatched = sum(row.get("global_id") in (None, "") for row in labelled)
    truth_to_global = defaultdict(set)
    for row in labelled:
        if row.get("global_id") not in (None, ""):
            truth_to_global[row["ground_truth_id"]].add(row["global_id"])
    splits = sum(max(0, len(values) - 1) for values in truth_to_global.values())
    return {"correct_matches": correct, "false_merges": merges, "false_splits": splits, "unmatched": unmatched, "ambiguous": sum(row.get("decision") == "AMBIGUOUS" for row in rows)}
