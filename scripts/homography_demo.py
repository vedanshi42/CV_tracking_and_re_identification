"""Transform illustrative calibration coordinates into a ground plane."""
from pathlib import Path
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiments.homography import CameraCalibration

config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "calibration_example.yaml").read_text())
calibration = CameraCalibration.from_config(config["cameras"][0])
print("Illustrative bottom-centre mapping:", calibration.transform((300, 550)))
