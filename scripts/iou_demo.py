"""Show why simple IoU association struggles with large motion/occlusion."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.iou import associate_by_iou

previous = [(0, 0, 100, 200), (200, 0, 300, 200)]
current = [(35, 0, 135, 200), (165, 0, 265, 200)]
print("IoU-only matches:", associate_by_iou(previous, current, threshold=0.3))
print("Unlike ByteTrack, this experiment has no motion prediction or low-score association.")
