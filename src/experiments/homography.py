"""Optional camera-to-ground-plane mapping, separate from Global-ID decisions."""
from dataclasses import dataclass
from typing import Sequence
import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    image_points: tuple[tuple[float, float], ...]
    ground_points: tuple[tuple[float, float], ...]

    @classmethod
    def from_config(cls, config: dict) -> "CameraCalibration":
        return cls(str(config["camera_id"]), tuple(map(tuple, config["image_points"])), tuple(map(tuple, config["ground_points"])))

    def matrix(self) -> np.ndarray:
        if len(self.image_points) < 4 or len(self.image_points) != len(self.ground_points):
            raise ValueError("Homography requires at least four paired image and ground points")
        matrix, _ = cv2.findHomography(np.asarray(self.image_points, np.float32), np.asarray(self.ground_points, np.float32), 0)
        if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
            raise ValueError("Calibration points produce an invalid or unstable homography")
        return matrix

    def transform(self, point: Sequence[float]) -> tuple[float, float]:
        transformed = cv2.perspectiveTransform(np.asarray([[point]], np.float32), self.matrix())[0, 0]
        if not np.isfinite(transformed).all():
            raise ValueError("Homography produced an invalid ground-plane point")
        return float(transformed[0]), float(transformed[1])
