"""Download official OpenCV YuNet and SFace ONNX assets used by FaceEmbedder."""
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
destination = ROOT / "models"
destination.mkdir(exist_ok=True)
for name, url in MODELS.items():
    target = destination / name
    if not target.exists():
        print(f"Downloading {name}")
        urlretrieve(url, target)
