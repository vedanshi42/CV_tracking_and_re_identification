"""Selective face evidence using OpenCV YuNet and SFace ONNX models."""

import cv2
import numpy as np

from .embedding_aggregator import normalize_embedding


class FaceEmbedder:
    """Return one quality-checked SFace embedding per person crop, or ``None``."""

    model_name = "opencv_sface"

    def __init__(self, detector_model: str, recognizer_model: str, min_face_size: int = 48,
                 min_confidence: float = 0.85, min_blur_variance: float = 30.0):
        self.detector = cv2.FaceDetectorYN.create(detector_model, "", (320, 320), min_confidence, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(recognizer_model, "")
        self.min_face_size = int(min_face_size)
        self.min_blur_variance = float(min_blur_variance)

    def embed(self, crop: np.ndarray):
        if crop is None or crop.size == 0:
            return None
        height, width = crop.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(crop)
        if faces is None:
            return None
        face = max(faces, key=lambda row: float(row[2] * row[3]))
        x, y, face_width, face_height = (int(value) for value in face[:4])
        if min(face_width, face_height) < self.min_face_size:
            return None
        clipped = crop[max(0, y):min(height, y + face_height), max(0, x):min(width, x + face_width)]
        if clipped.size == 0 or cv2.Laplacian(cv2.cvtColor(clipped, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() < self.min_blur_variance:
            return None
        aligned = self.recognizer.alignCrop(crop, face)
        return normalize_embedding(self.recognizer.feature(aligned).reshape(-1))
