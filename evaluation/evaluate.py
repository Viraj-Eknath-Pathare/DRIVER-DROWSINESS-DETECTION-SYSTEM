"""
Evaluation script for measuring detection performance.
Computes precision, recall, F1, and confusion matrix on labeled data.

Usage:
    python -m evaluation.evaluate --data-dir data/labeled
"""
import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from loguru import logger

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import DrowsinessDetector
from src.events import EventDetector
from src.logic import DrowsinessLogic, DrowsinessState
from src.risk import RiskScorer


def load_labels(labels_path: str) -> pd.DataFrame:
    """Load ground truth labels from CSV."""
    df = pd.read_csv(labels_path)
    required = ["frame", "label"]  # label: 0=alert, 1=drowsy
    if not all(col in df.columns for col in required):
        raise ValueError(f"Labels CSV must have columns: {required}")
    return df


def evaluate_video(video_path: str, labels: pd.DataFrame) -> dict:
    """
    Evaluate detection on a single video against ground truth labels.
    
    Returns dict with TP, TN, FP, FN, precision, recall, F1.
    """
    import cv2
    
    detector = DrowsinessDetector()
    event_detector = EventDetector()
    logic = DrowsinessLogic()
    risk_scorer = RiskScorer()
    
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    predictions = []
    ground_truth = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        detection = detector.process_frame(frame)
        events = event_detector.detect(detection)
        state = logic.update(
            ear=detection.get("ear", 1.0),
            mar=detection.get("mar", 0.0),
            head_pose=detection.get("head_pose", {}),
        )
        
        # Prediction: drowsy if state != ALERT
        pred = 1 if state != DrowsinessState.ALERT else 0
        predictions.append(pred)
        
        # Get ground truth for this frame if available
        if frame_idx < len(labels):
            gt = int(labels.iloc[frame_idx]["label"])
            ground_truth.append(gt)
        
        frame_idx += 1
    
    cap.release()
    detector.close()
    
    # Compute metrics
    n = min(len(predictions), len(ground_truth))
    preds = np.array(predictions[:n])
    gts = np.array(ground_truth[:n])
    
    tp = int(np.sum((preds == 1) & (gts == 1)))
    tn = int(np.sum((preds == 0) & (gts == 0)))
    fp = int(np.sum((preds == 1) & (gts == 0)))
    fn = int(np.sum((preds == 0) & (gts == 1)))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / n if n > 0 else 0.0
    
    return {
        "video": os.path.basename(video_path),
        "frames_evaluated": n,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate drowsiness detection")
    parser.add_argument("--data-dir", default="data/labeled", help="Directory with videos and labels")
    parser.add_argument("--output", default="evaluation/results.json", help="Output JSON path")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)
    
    # Find video-label pairs
    results = []
    for video in data_dir.glob("*.mp4"):
        label_file = video.with_suffix(".csv")
        if not label_file.exists():
            logger.warning(f"No labels for {video.name}, skipping")
            continue
        
        logger.info(f"Evaluating {video.name}...")
        labels = load_labels(str(label_file))
        result = evaluate_video(str(video), labels)
        results.append(result)
        logger.info(f"  Accuracy={result['accuracy']}, F1={result['f1_score']}")
    
    if not results:
        logger.error("No videos found to evaluate")
        sys.exit(1)
    
    # Aggregate
    summary = {
        "timestamp": datetime.now().isoformat(),
        "num_videos": len(results),
        "avg_accuracy": round(np.mean([r["accuracy"] for r in results]), 4),
        "avg_precision": round(np.mean([r["precision"] for r in results]), 4),
        "avg_recall": round(np.mean([r["recall"] for r in results]), 4),
        "avg_f1": round(np.mean([r["f1_score"] for r in results]), 4),
        "per_video": results,
    }
    
    # Save
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"\n{'='*50}")
    logger.info(f"EVALUATION SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"Videos: {summary['num_videos']}")
    logger.info(f"Accuracy:  {summary['avg_accuracy']:.2%}")
    logger.info(f"Precision: {summary['avg_precision']:.2%}")
    logger.info(f"Recall:    {summary['avg_recall']:.2%}")
    logger.info(f"F1 Score:  {summary['avg_f1']:.2%}")
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()