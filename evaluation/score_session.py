"""
Score a labeled session CSV against the system's risk levels.

Usage:
    python -m evaluation.score_session
    python -m evaluation.score_session evaluation/labeled_session.csv
"""
import argparse
import csv
import sys
from pathlib import Path


def load_rows(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                gt = int(r.get("ground_truth", "0").strip())
            except ValueError:
                continue
            level = (r.get("level") or "").strip().upper()
            rows.append({"level": level, "ground_truth": gt})
    return rows


def compute(rows, positive_levels=("MEDIUM", "HIGH")):
    tp = tn = fp = fn = 0
    for r in rows:
        pred = 1 if r["level"] in positive_levels else 0
        gt = r["ground_truth"]
        if pred == 1 and gt == 1:
            tp += 1
        elif pred == 0 and gt == 0:
            tn += 1
        elif pred == 1 and gt == 0:
            fp += 1
        elif pred == 0 and gt == 1:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0
    return {
        "n": len(rows),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="evaluation/labeled_session.csv")
    args = parser.parse_args()

    path = Path(args.csv_path)
    if not path.exists():
        print(f"CSV not found: {path}", file=sys.stderr)
        sys.exit(1)

    rows = load_rows(path)
    if not rows:
        print(f"No usable rows in {path}", file=sys.stderr)
        sys.exit(1)

    # Two thresholds: MEDIUM+ as drowsy (sensitive) vs HIGH only (strict)
    for name, levels in [("MEDIUM-or-HIGH", ("MEDIUM", "HIGH")),
                         ("HIGH-only",       ("HIGH",))]:
        m = compute(rows, levels)
        print(f"\n=== Threshold: {name} ===")
        for k, v in m.items():
            print(f"  {k:>10}: {v}")


if __name__ == "__main__":
    main()