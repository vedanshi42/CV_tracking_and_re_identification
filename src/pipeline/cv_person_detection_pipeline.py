"""Connect frame sources, person detection, tracking, Re-ID, VLM indexing, and output."""

import ctypes
import re
import sys
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import Callable, Optional

import cv2
import numpy as np

from src.input.multi_camera_source import MultiCameraSource
from src.tracking.tracker import PersonTracker, TrackedObject
from src.utils.metrics import FPSMeter
from src.visualization.annotator import FrameAnnotator
from src.vlm import AutoVLMIndexer, SnapshotIndex, VLMQueryController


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
        vlm_config: Optional[dict] = None,
        vlm_controller: Optional[VLMQueryController] = None,
        vlm_indexer: Optional[AutoVLMIndexer] = None,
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

        vlm_config = vlm_config or {}
        index_path = vlm_config.get("index_path", "data/vlm_snapshot_index.json")
        crops_dir = vlm_config.get("crops_dir", "data/vlm_crops")
        allow_download = bool(vlm_config.get("allow_model_download", False))
        model_name = vlm_config.get("model_name", "ViT-B-32")
        pretrained = vlm_config.get("pretrained", "laion2b_s34b_b79k")
        vlm_device = vlm_config.get("device")
        similarity_threshold = float(vlm_config.get("similarity_threshold", 0.20))
        group_by_global_id = bool(vlm_config.get("group_by_global_id", True))

        self._vlm_indexer = vlm_indexer
        shared_index = vlm_indexer.index if vlm_indexer is not None else None
        if self._vlm_indexer is None and vlm_config.get("auto_index", False):
            shared_index = SnapshotIndex(
                index_path,
                max_records=vlm_config.get("max_indexed_crops", 500),
                auto_flush=False,
                managed_crops_dir=crops_dir,
            )
            self._vlm_indexer = AutoVLMIndexer(
                index=shared_index,
                crops_dir=crops_dir,
                enabled=True,
                model_name=model_name,
                pretrained=pretrained,
                device=vlm_device,
                allow_model_download=allow_download,
                sample_interval_frames=vlm_config.get("sample_interval_frames", 15),
                min_interval_seconds=vlm_config.get("min_interval_seconds", 1.0),
                force_refresh_seconds=vlm_config.get("force_refresh_seconds", 12.0),
                max_crops_per_track=vlm_config.get("max_crops_per_track", 6),
                duplicate_similarity_threshold=vlm_config.get("duplicate_similarity_threshold", 0.97),
                min_confidence=vlm_config.get("min_confidence", 0.50),
                min_crop_width=vlm_config.get("min_crop_width", 48),
                min_crop_height=vlm_config.get("min_crop_height", 80),
                min_blur_variance=vlm_config.get("min_blur_variance", 25.0),
                max_queue_size=vlm_config.get("max_queue_size", 32),
            )

        self._vlm = vlm_controller or VLMQueryController(
            index_path=index_path,
            allow_model_download=allow_download,
            model_name=model_name,
            pretrained=pretrained,
            device=vlm_device,
            similarity_threshold=similarity_threshold,
            group_by_global_id=group_by_global_id,
            shared_index=shared_index,
            embedder_factory=self._vlm_indexer._get_embedder if self._vlm_indexer is not None else None,
        )
        self._vlm_query = ""
        self._vlm_input_active = False
        self._vlm_message = "Press / to search indexed people"
        self._vlm_thumb_cache: dict[str, Optional[np.ndarray]] = {}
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
                source_statuses = getattr(self.source, "status", {})
                for source_id, video_source in self.source.sources.items():
                    status = source_statuses.get(source_id, "active")
                    if status == "active":
                        print(f"Opened {source_id}: {video_source.metadata}")
                    else:
                        print(f"Source {source_id} unavailable ({status})", file=sys.stderr)
                    with self._state_lock:
                        self.latest_state["cameras"].setdefault(
                            source_id,
                            {
                                "status": status,
                                "detected_people": 0,
                                "active_tracks": 0,
                                "local_track_ids": [],
                                "global_ids": [],
                                "processing_fps": 0.0,
                            },
                        )

                while not stop_requested:
                    packets = self.source.read()
                    self._sync_camera_statuses()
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

                        if self._vlm_indexer is not None:
                            vlm_tracks = tracks
                            if not self.tracking_enabled and detections:
                                vlm_tracks = [
                                    TrackedObject(det.bbox, idx + 1, det.confidence)
                                    for idx, det in enumerate(detections)
                                ]
                            self._vlm_indexer.process_tracks(
                                camera_id=source_id,
                                frame=packet.frame,
                                tracks=vlm_tracks,
                                global_ids=global_ids,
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
                        processing_fps = fps_meter.stop()
                        self._update_state(
                            source_id, packet, detections, tracks, global_ids, zone_reports, crowd_statuses
                        )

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
                        stop_requested = self._handle_key(key)
        finally:
            self._release_writers()
            if self._vlm_indexer is not None:
                self._vlm_indexer.close()
            if self.reid_service is not None:
                self.reid_service.close()
            if self.display:
                cv2.destroyAllWindows()
        return frame_totals

    def _sync_camera_statuses(self) -> None:
        source_statuses = getattr(self.source, "status", None)
        if not source_statuses:
            return
        with self._state_lock:
            for source_id, status in source_statuses.items():
                camera_state = self.latest_state["cameras"].setdefault(
                    source_id,
                    {
                        "status": status,
                        "detected_people": 0,
                        "active_tracks": 0,
                        "local_track_ids": [],
                        "global_ids": [],
                        "processing_fps": 0.0,
                    },
                )
                camera_state["status"] = status

    def _update_state(
        self, source_id, packet, detections, tracks, global_ids, zone_reports, crowd_statuses
    ) -> None:
        source_status = getattr(self.source, "status", {}).get(source_id, "active")
        with self._state_lock:
            self.latest_state["cameras"][source_id] = {
                "status": source_status,
                "frame_sequence": packet.sequence,
                "detected_people": len(detections),
                "active_tracks": len(tracks),
                "local_track_ids": sorted(track.track_id for track in tracks),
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
                    "cumulative_entries": report.cumulative_entries,
                    "cumulative_exits": report.cumulative_exits,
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
                state["cameras"].setdefault(
                    source_id,
                    {
                        "status": getattr(self.source, "status", {}).get(source_id, "waiting"),
                        "detected_people": 0,
                        "active_tracks": 0,
                        "local_track_ids": [],
                        "global_ids": [],
                        "processing_fps": 0.0,
                    },
                )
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
        """Make a compact, aspect-preserving local monitoring board."""
        screen_width, screen_height = self._screen_size()
        max_width = max(720, int(screen_width * 0.90))
        max_height = max(520, int(screen_height * 0.80))
        sidebar_width = min(400, max(280, max_width // 3))
        camera_columns = 2 if len(frames) > 1 else 1
        camera_rows = (len(frames) + camera_columns - 1) // camera_columns
        feed_width = max_width - sidebar_width
        tile_width = feed_width // camera_columns
        tile_height = max_height // camera_rows

        with self._state_lock:
            state = deepcopy(self.latest_state)
        cameras = state["cameras"]
        zones = state["zones"]

        tiles = []
        for camera_id, frame in frames.items():
            tile = self._fit_frame(frame, tile_width, tile_height)
            cam_info = cameras.get(camera_id, {})
            cam_status = cam_info.get("status", "active")
            cam_fps = cam_info.get("processing_fps", 0.0)
            cv2.rectangle(tile, (0, 0), (tile_width, 34), (30, 30, 38), -1)
            header = f"{camera_id} [{cam_status}] | {cam_fps:.1f} FPS"
            cv2.putText(tile, header[:48], (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 230, 230), 2, cv2.LINE_AA)
            tiles.append(tile)
        rows = [
            np.hstack(tiles[index:index + camera_columns])
            if len(tiles[index:index + camera_columns]) == camera_columns
            else np.hstack((tiles[index], np.zeros_like(tiles[index])))
            for index in range(0, len(tiles), 2)
        ]
        feed_panel = np.vstack(rows)
        sidebar = np.full((feed_panel.shape[0], sidebar_width, 3), (26, 26, 32), dtype=np.uint8)

        total_tracks = sum(camera.get("active_tracks", 0) for camera in cameras.values())
        global_ids = {gid for camera in cameras.values() for gid in camera.get("global_ids", [])}
        self._panel_title(sidebar, "LIVE MONITOR", 28)
        self._metric_card(sidebar, "People tracked", str(total_tracks), 42)
        self._metric_card(sidebar, "Active Global IDs", str(len(global_ids)), 114)

        y = 205
        self._panel_title(sidebar, "CAMERA HEALTH", y)
        y += 22
        for name, details in cameras.items():
            if y > sidebar.shape[0] - 240:
                break
            status = details.get("status", "waiting")
            if status == "active":
                color = (110, 210, 110)
            elif status == "stale":
                color = (60, 185, 245)
            elif status in ("ended", "waiting"):
                color = (170, 170, 170)
            else:
                color = (80, 90, 245)
            fps = details.get("processing_fps", 0.0)
            people = details.get("detected_people", 0)
            local_ids = details.get("local_track_ids", [])
            gids = details.get("global_ids", [])
            cv2.putText(sidebar, f"{name}: {status} ({fps:.1f} FPS, P:{people})", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
            y += 18
            id_line = f"  L:{local_ids[:5]} G:{gids[:5]}"
            cv2.putText(sidebar, id_line[:44], (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (195, 195, 205), 1, cv2.LINE_AA)
            y += 20

        y += 6
        self._panel_title(sidebar, "ZONES & CROWD", y)
        y += 22
        if not zones:
            cv2.putText(sidebar, "No zones configured", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1, cv2.LINE_AA)
            y += 20
        for zone, details in zones.items():
            if y > sidebar.shape[0] - 190:
                break
            cap = details.get("capacity")
            occ_str = f"{details['occupancy']}/{cap}" if cap is not None else str(details["occupancy"])
            text = f"{zone}: {occ_str} | {details.get('crowd_level') or 'N/A'}"
            cv2.putText(sidebar, text[:44], (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 230, 230), 1, cv2.LINE_AA)
            y += 17
            footfall = f"  In:{details.get('cumulative_entries', 0)} Out:{details.get('cumulative_exits', 0)}"
            cv2.putText(sidebar, footfall, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (180, 190, 205), 1, cv2.LINE_AA)
            y += 20

        vlm_top = max(y + 10, sidebar.shape[0] - 195)
        if vlm_top < sidebar.shape[0] - 60:
            self._draw_vlm_panel(sidebar, vlm_top)

        cv2.putText(sidebar, "/ search | Q/Esc stop", (16, sidebar.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
        return np.hstack((feed_panel, sidebar))

    def _draw_vlm_panel(self, sidebar: np.ndarray, top: int) -> None:
        self._panel_title(sidebar, "VLM VISUAL SEARCH", top)
        y = top + 20
        if self._vlm_indexer is not None:
            cv2.putText(
                sidebar,
                self._vlm_indexer.status_message[:44],
                (16, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (160, 185, 205),
                1,
                cv2.LINE_AA,
            )
            y += 18

        is_searching, last_query, results, error = self._vlm.poll_result()
        if self._vlm_input_active:
            prompt = f"> {self._vlm_query}_"
        elif is_searching:
            prompt = f"Searching: {last_query}"
        elif error:
            prompt = error
        elif results:
            prompt = f"Query '{last_query}' ({len(results)} match)"
        else:
            prompt = self._vlm_message

        cv2.putText(sidebar, prompt[:44], (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (235, 235, 235), 1, cv2.LINE_AA)
        y += 18

        if results and not self._vlm_input_active and not is_searching:
            thumb_w, thumb_h = 56, 84
            best_path = results[0].get("snapshot_path")
            thumb = self._load_thumbnail(best_path, thumb_w, thumb_h)
            text_x = 16
            if thumb is not None and y + thumb_h < sidebar.shape[0] - 24:
                sidebar[y:y + thumb_h, 16:16 + thumb_w] = thumb
                text_x = 16 + thumb_w + 10
            for idx, item in enumerate(results[:3]):
                if y + idx * 24 + 14 >= sidebar.shape[0] - 24:
                    break
                gid = item.get("global_id", item.get("predicted_global_id"))
                gid_tag = f"G:{gid}" if gid is not None else f"L:{item.get('local_track_id')}"
                obs = item.get("observation_count", 1)
                obs_tag = f" ({obs}x)" if obs > 1 else ""
                line = f"{idx + 1}. {gid_tag} {item.get('camera_id')} {item['similarity']:.2f}{obs_tag}"
                cv2.putText(sidebar, line[:34], (text_x, y + 14 + idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (180, 235, 195), 1, cv2.LINE_AA)

    def _load_thumbnail(self, snapshot_path: Optional[str], width: int, height: int) -> Optional[np.ndarray]:
        if not snapshot_path:
            return None
        if snapshot_path not in self._vlm_thumb_cache:
            if len(self._vlm_thumb_cache) > 64:
                self._vlm_thumb_cache.clear()
            img = cv2.imread(str(snapshot_path)) if Path(snapshot_path).is_file() else None
            self._vlm_thumb_cache[snapshot_path] = (
                self._fit_frame(img, width, height) if img is not None and img.size > 0 else None
            )
        return self._vlm_thumb_cache[snapshot_path]

    def _handle_key(self, key: int) -> bool:
        if self._vlm_input_active:
            if key in (13, 10):
                self._vlm.submit_query(self._vlm_query, limit=5)
                self._vlm_input_active, self._vlm_query = False, ""
            elif key in (8, 127):
                self._vlm_query = self._vlm_query[:-1]
            elif key == 27:
                self._vlm_input_active, self._vlm_query = False, ""
            elif 32 <= key <= 126:
                self._vlm_query += chr(key)
            return False
        if key == ord("/"):
            self._vlm_input_active, self._vlm_query = True, ""
            return False
        return key in (ord("q"), 27)

    @staticmethod
    def _fit_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
        """Fit a frame inside a tile without stretching people or camera images."""
        canvas = np.full((height, width, 3), (15, 15, 18), dtype=np.uint8)
        scale = min(width / frame.shape[1], height / frame.shape[0])
        resized = cv2.resize(frame, (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale))))
        top = (height - resized.shape[0]) // 2
        left = (width - resized.shape[1]) // 2
        canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        return canvas

    @staticmethod
    def _panel_title(panel: np.ndarray, title: str, y: int) -> None:
        cv2.putText(panel, title, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 205, 255), 2, cv2.LINE_AA)

    @staticmethod
    def _metric_card(panel: np.ndarray, label: str, value: str, top: int) -> None:
        cv2.rectangle(panel, (12, top), (panel.shape[1] - 12, top + 60), (45, 45, 54), -1)
        cv2.putText(panel, label, (22, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 205, 205), 1, cv2.LINE_AA)
        cv2.putText(panel, value, (22, top + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2, cv2.LINE_AA)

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
