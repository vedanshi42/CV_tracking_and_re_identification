"""Draw detection, tracking, and processing information on BGR frames."""

from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from src.detection.detector import Detection
from src.tracking.tracker import TrackedObject


class FrameAnnotator:
    """Create readable bounding boxes and status text for one processed frame."""

    def annotate(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        tracks: Sequence[TrackedObject],
        frame_number: int,
        processing_fps: float,
        source_fps: Optional[float] = None,
        camera_id: Optional[str] = None,
        tracking_enabled: bool = True,
        global_ids: Optional[Mapping[int, int]] = None,
        zones: Sequence = (),
        crowd_statuses: Mapping[str, object] | None = None,
    ) -> np.ndarray:
        annotated = frame.copy()
        self._draw_zones(annotated, camera_id, zones, crowd_statuses or {})
        objects = tracks if tracking_enabled else detections
        for item in objects:
            x1, y1, x2, y2 = (int(round(value)) for value in item.bbox)
            if tracking_enabled:
                track_id = item.track_id
                color = self._color(track_id)
                global_id = (global_ids or {}).get(track_id)
                identity = f"L:{track_id}" if global_id is None else f"L:{track_id} | G:{global_id}"
                label = f"Person {identity} | {item.confidence:.2f}"
            else:
                color = (40, 210, 40)
                label = f"Person {item.confidence:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label_y = max(18, y1 - 8)
            (label_width, label_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            cv2.rectangle(
                annotated,
                (x1, max(0, label_y - label_height - baseline - 4)),
                (x1 + label_width + 6, label_y + baseline + 3),
                (235, 235, 235),
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        source_fps_text = f"{source_fps:.1f}" if source_fps else "unknown"
        camera_text = f" | Camera: {camera_id}" if camera_id else ""
        status = (
            f"Frame: {frame_number} | People: {len(detections)} | "
            f"Tracks: {len(tracks) if tracking_enabled else 0} | "
            f"Processing: {processing_fps:.1f} FPS | Source: {source_fps_text} FPS"
            f"{camera_text}"
        )
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(
            annotated,
            status,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return annotated

    @staticmethod
    def _draw_zones(frame, camera_id, zones, crowd_statuses) -> None:
        for zone in zones:
            if zone.camera_id != camera_id:
                continue
            points = np.asarray(zone.polygon, dtype=np.int32).reshape((-1, 1, 2))
            status = crowd_statuses.get(zone.zone_id)
            color = (0, 165, 255) if status is None or status.level in ("LOW", "UNKNOWN") else (0, 0, 255)
            cv2.polylines(frame, [points], True, color, 2)
            label = zone.name
            if status is not None:
                percentage = "-" if status.occupancy_percentage is None else f"{status.occupancy_percentage:.0f}%"
                label = f"{zone.name}: {status.occupancy} ({percentage}) {status.level}"
            point = tuple(points[0, 0])
            cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    @staticmethod
    def _color(track_id: int) -> tuple[int, int, int]:
        """Return readable, deliberately dark BGR colours for local tracks."""
        palette = (
            (70, 35, 15),   # dark blue
            (25, 65, 120),  # brown
            (20, 75, 20),   # dark green
            (35, 35, 35),   # charcoal
        )
        return palette[(int(track_id) - 1) % len(palette)]
