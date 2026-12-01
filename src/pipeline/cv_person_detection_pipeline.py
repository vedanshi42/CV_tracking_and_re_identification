"""Connect frame sources, person detection, tracking, Re-ID, and output."""

import re
import sys
import ctypes
from copy import deepcopy
from threading import RLock
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from src.input.multi_camera_source import MultiCameraSource
from src.tracking.tracker import PersonTracker
from src.utils.metrics import FPSMeter
from src.visualization.annotator import FrameAnnotator


class CVPersonDetectionPipeline:
    """Run the CV person-detection pipeline on every configured feed."""

    def __init__(
        self,
        source: MultiCameraSource,
        detector,
        tracking_enabled: bool = True,
        tracker_config: Optional[dict] = None,
        display: bool = True,
        save_output: bool = False,
        output_path: Optional[str] = None,
        output_fps: float = 30.0,
        output_codec: str = "mp4v",
        annotator: Optional[FrameAnnotator] = None,
        tracker_factory: Optional[Callable] = None,
        reid_service=None,
        zone_manager=None,
        crowd_analyzer=None,
    ):
        if save_output and not output_path:
            raise ValueError("output_path is required when save_output is enabled")
        if output_fps <= 0:
            raise ValueError("output_fps must be greater than zero")
        if len(output_codec) != 4:
            raise ValueError("output_codec must be a four-character OpenCV codec")

        self.source = source
        self.detector = detector
        self.tracking_enabled = tracking_enabled
        self.tracker_config = tracker_config or {}
        self.display = display
        self.save_output = save_output
        self.output_path = Path(output_path) if output_path else None
        self.output_fps = float(output_fps)
        self.output_codec = output_codec
        self.annotator = annotator or FrameAnnotator()
        self.tracker_factory = tracker_factory or PersonTracker
        self.reid_service = reid_service
        self.zone_manager = zone_manager
        self.crowd_analyzer = crowd_analyzer
        self._trackers = {}
        self._fps_meters = {}
        self._writers = {}
        self._writer_failures = set()
        self._dashboard_window_ready = False
        self.latest_state = {"cameras": {}, "zones": {}, "identity_diagnostics": []}
        self.latest_frames = {}
        self._state_lock = RLock()

    def run(self) -> dict:
        """Process feeds until they end or the user presses q/Escape."""
        frame_totals = {source_id: 0 for source_id in self.source.sources}
        stop_requested = False
        display_frames = {}
        try:
            with self.source:
                for source_id, video_source in self.source.sources.items():
                    print(f"Opened {source_id}: {video_source.metadata}")
                    self.latest_state["cameras"].setdefault(
                        source_id,
                        {
                            "status": getattr(self.source, "status", {}).get(source_id, "active"),
                            "active_tracks": 0,
                            "global_ids": [],
                            "processing_fps": 0.0,
                        },
                    )

                while not stop_requested:
                    packets = self.source.read()
                    if packets is None:
                        break
                    for source_id, packet in packets.items():
                        fps_meter = self._fps_meters.setdefault(source_id, FPSMeter())
                        fps_meter.start()

                        detections = self.detector.detect(packet.frame)
                        tracks = []
                        if self.tracking_enabled:
                            tracker = self._trackers.get(source_id)
                            if tracker is None:
                                tracker = self.tracker_factory(self.tracker_config)
                                self._trackers[source_id] = tracker
                            tracks = tracker.update(detections, packet.frame)

                        global_ids = {}
                        if self.reid_service is not None and tracks:
                            global_ids = self.reid_service.identify(
                                camera_id=source_id,
                                frame=packet.frame,
                                tracks=tracks,
                                frame_sequence=packet.sequence,
                                timestamp=packet.timestamp,
                            )

                        zone_reports = []
                        crowd_statuses = {}
                        if self.zone_manager is not None:
                            zone_reports = self.zone_manager.update(source_id, tracks, global_ids)
                            if self.crowd_analyzer is not None:
                                crowd_statuses = {
                                    report.zone_id: self.crowd_analyzer.analyze(report)
                                    for report in zone_reports
                                }
                        self._update_state(
                            source_id, packet, detections, tracks, global_ids, zone_reports, crowd_statuses
                        )

                        processing_fps = fps_meter.stop()

                        annotated = self.annotator.annotate(
                            frame=packet.frame,
                            detections=detections,
                            tracks=tracks,
                            frame_number=packet.sequence,
                            processing_fps=processing_fps,
                            source_fps=packet.metadata.fps,
                            camera_id=source_id,
                            tracking_enabled=self.tracking_enabled,
                            global_ids=global_ids,
                            zones=self.zone_manager.zones if self.zone_manager is not None else (),
                            crowd_statuses=crowd_statuses,
                        )
                        frame_totals[source_id] += 1
                        self._write_frame(source_id, annotated, packet.metadata.fps)
                        with self._state_lock:
                            self.latest_frames[source_id] = annotated.copy()

                        if self.display:
                            display_frames[source_id] = annotated
                    if self.display:
                        if display_frames:
                            board = self._compose_dashboard(display_frames)
                            if not self._dashboard_window_ready:
                                cv2.namedWindow("CV Person Tracking Dashboard", cv2.WINDOW_NORMAL)
                                cv2.resizeWindow("CV Person Tracking Dashboard", board.shape[1], board.shape[0])
                                self._dashboard_window_ready = True
                            cv2.imshow("CV Person Tracking Dashboard", board)
                        key = cv2.waitKey(1) & 0xFF
                        stop_requested = key in (ord("q"), 27)
        finally:
            self._release_writers()
            if self.reid_service is not None:
                self.reid_service.close()
            if self.display:
                cv2.destroyAllWindows()
        return frame_totals

    def _update_state(
        self, source_id, packet, detections, tracks, global_ids, zone_reports, crowd_statuses
    ) -> None:
        with self._state_lock:
            self.latest_state["cameras"][source_id] = {
            "status": "active",
            "frame_sequence": packet.sequence,
            "detected_people": len(detections),
            "active_tracks": len(tracks),
            "global_ids": sorted(set(global_ids.values())),
            "processing_fps": self._fps_meters[source_id].fps,
            "timestamp": packet.timestamp,
            }
            for report in zone_reports:
                self.latest_state["zones"][report.zone_id] = {
                "occupancy": report.occupancy,
                "capacity": report.capacity,
                "local_track_ids": report.local_track_ids,
                "global_ids": report.global_ids,
                "entered_track_ids": report.entered_track_ids,
                "exited_track_ids": report.exited_track_ids,
                "crowd_level": crowd_statuses.get(report.zone_id).level if report.zone_id in crowd_statuses else None,
                }
            if self.reid_service is not None:
                self.latest_state["identity_diagnostics"] = [
                diagnostic.__dict__ for diagnostic in self.reid_service.identity_manager.recent_diagnostics()
                ]

    def snapshot(self):
        """Thread-safe dashboard view; inference is never performed here."""
        with self._state_lock:
            state = deepcopy(self.latest_state)
            for source_id in self.source.sources:
                state["cameras"].setdefault(source_id, {"status": getattr(self.source, "status", {}).get(source_id, "waiting"), "active_tracks": 0, "global_ids": [], "processing_fps": 0.0})
            return state, {key: value.copy() for key, value in self.latest_frames.items()}

    def _write_frame(self, source_id: str, frame, source_fps: Optional[float]) -> None:
        if not self.save_output or source_id in self._writer_failures:
            return
        writer = self._writers.get(source_id)
        if writer is None:
            output_path = self._output_path_for(source_id)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            fps = source_fps if source_fps and source_fps > 0 else self.output_fps
            try:
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*self.output_codec),
                    float(fps),
                    (width, height),
                )
            except cv2.error as exc:
                self._writer_failures.add(source_id)
                print(
                    f"Could not initialize output video writer for {source_id!r} "
                    f"at {output_path}: {exc}; continuing without recording this feed.",
                    file=sys.stderr,
                )
                return
            if not writer.isOpened():
                writer.release()
                self._writer_failures.add(source_id)
                print(
                    f"Could not initialize output video writer for {source_id!r} "
                    f"at {output_path}; continuing without recording this feed.",
                    file=sys.stderr,
                )
                return
            self._writers[source_id] = writer
        writer.write(frame)

    def _output_path_for(self, source_id: str) -> Path:
        if len(self.source.sources) == 1:
            return self.output_path
        safe_source_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", source_id)
        return self.output_path.with_name(
            f"{self.output_path.stem}_{safe_source_id}{self.output_path.suffix}"
        )

    def _release_writers(self) -> None:
        for writer in self._writers.values():
            writer.release()
        self._writers.clear()

    def _compose_dashboard(self, frames: dict) -> np.ndarray:
        """Make one simple local UI: live feeds on the left and useful stats on the right."""
        screen_width, screen_height = self._screen_size()
        # Leave room for the operating-system taskbar/window chrome.
        max_width = max(640, int(screen_width * 0.90))
        max_height = max(480, int(screen_height * 0.78))
        sidebar_width = min(360, max(250, max_width // 4))
        camera_columns = 2 if len(frames) > 1 else 1
        camera_rows = (len(frames) + camera_columns - 1) // camera_columns
        tile_width = max(320, (max_width - sidebar_width) // camera_columns)
        tile_height = max(180, max_height // camera_rows)
        tiles = []
        for camera_id, frame in frames.items():
            tile = cv2.resize(frame, (tile_width, tile_height))
            cv2.putText(tile, camera_id, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            tiles.append(tile)
        rows = [np.hstack(tiles[index:index + 2]) if len(tiles[index:index + 2]) == 2
                else np.hstack((tiles[index], np.zeros_like(tiles[index])))
                for index in range(0, len(tiles), 2)]
        feed_panel = np.vstack(rows)
        sidebar = np.zeros((feed_panel.shape[0], 360, 3), dtype=np.uint8)
        cameras = self.latest_state["cameras"]
        total_tracks = sum(camera.get("active_tracks", 0) for camera in cameras.values())
        global_ids = {gid for camera in cameras.values() for gid in camera.get("global_ids", [])}
        lines = [
            ("LIVE STATISTICS", (0, 220, 255)),
            (f"People tracked: {total_tracks}", (255, 255, 255)),
            (f"Global IDs: {len(global_ids)}", (255, 255, 255)),
            ("", (255, 255, 255)),
            ("CAMERAS", (0, 220, 255)),
        ]
        lines.extend((f"{name}: {details.get('status', 'waiting')}", (100, 255, 100)) for name, details in cameras.items())
        lines.append(("", (255, 255, 255)))
        lines.append(("ZONES", (0, 220, 255)))
        lines.extend((f"{zone}: {details['occupancy']} | {details.get('crowd_level') or 'N/A'}", (255, 255, 255)) for zone, details in self.latest_state["zones"].items())
        lines.append(("Press Q or Esc to stop", (180, 180, 180)))
        y = 35
        for text, color in lines:
            cv2.putText(sidebar, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
            y += 30
        return np.hstack((feed_panel, sidebar))

    @staticmethod
    def _screen_size() -> tuple[int, int]:
        """Read the active Windows display size; use a conservative fallback elsewhere."""
        try:
            return (
                int(ctypes.windll.user32.GetSystemMetrics(0)),
                int(ctypes.windll.user32.GetSystemMetrics(1)),
            )
        except (AttributeError, OSError):
            return 1280, 720
