"""Independent buffered capture for live sources with timestamped packets."""

from queue import Empty, Queue
import logging
from threading import Event, Thread
from time import time
from typing import Mapping, Optional

from .video_source import FramePacket, VideoSource

LOGGER = logging.getLogger(__name__)


class ConcurrentMultiCameraSource:
    """Read webcams/streams independently while keeping file reads sequential.

    Each live source owns a short latest-frame queue. Slow or disconnected live
    feeds no longer block the other feeds. This is lightweight timestamp-aware
    capture, not hardware frame synchronization.
    """

    def __init__(
        self,
        sources: Mapping[str, VideoSource],
        buffer_size: int = 2,
        stale_timeout_seconds: float = 5.0,
    ):
        if not sources or buffer_size < 1:
            raise ValueError("sources and a positive buffer_size are required")
        self.sources = dict(sources)
        self.buffer_size = int(buffer_size)
        self.stale_timeout_seconds = max(0.5, float(stale_timeout_seconds))
        self._queues = {source_id: Queue(maxsize=self.buffer_size) for source_id in self.sources}
        self._sequences = {source_id: 0 for source_id in self.sources}
        self._last_frame_time = {source_id: 0.0 for source_id in self.sources}
        self._threads = {}
        self._stop = Event()
        self._active_ids = []
        self.status = {source_id: "disconnected" for source_id in self.sources}

    def open(self) -> None:
        self._stop.clear()
        self._active_ids = []
        now = time()
        for source_id, source in self.sources.items():
            try:
                source.open()
                self.status[source_id] = "active"
                self._last_frame_time[source_id] = now
                self._active_ids.append(source_id)
                if getattr(source, "is_live", False):
                    thread = Thread(target=self._capture_live, args=(source_id,), daemon=True)
                    self._threads[source_id] = thread
                    thread.start()
            except Exception as exc:
                self.status[source_id] = f"error: {exc}"
                LOGGER.warning("Could not open source %s: %s", source_id, exc)
        if not self._active_ids:
            raise RuntimeError("Could not open any configured video source")

    def read(self) -> Optional[dict[str, FramePacket]]:
        packets = {}
        remaining = []
        now = time()
        for source_id in self._active_ids:
            source = self.sources[source_id]
            if getattr(source, "is_live", False):
                try:
                    packet = self._queues[source_id].get(timeout=0.02)
                    self._last_frame_time[source_id] = packet.timestamp
                    self.status[source_id] = "active"
                    packets[source_id] = packet
                    remaining.append(source_id)
                except Empty:
                    if self.status[source_id] in ("active", "stale"):
                        if now - self._last_frame_time.get(source_id, now) > self.stale_timeout_seconds:
                            self.status[source_id] = "stale"
                        remaining.append(source_id)
                continue
            try:
                frame = source.read()
            except Exception as exc:
                LOGGER.warning("Source %s read error: %s", source_id, exc)
                source.release()
                self.status[source_id] = "disconnected"
                continue
            if frame is None:
                source.release()
                self.status[source_id] = "ended"
                continue
            packets[source_id] = self._packet(source_id, frame)
            remaining.append(source_id)
        self._active_ids = remaining
        return packets or (None if not self._active_ids else {})

    def release(self) -> None:
        self._stop.set()
        for thread in self._threads.values():
            thread.join(timeout=1.0)
        self._threads.clear()
        for source in self.sources.values():
            source.release()
        self._active_ids = []

    def _capture_live(self, source_id: str) -> None:
        source = self.sources[source_id]
        while not self._stop.is_set():
            try:
                frame = source.read()
            except Exception:
                self.status[source_id] = "disconnected"
                return
            if frame is None:
                self.status[source_id] = "ended"
                return
            packet = self._packet(source_id, frame)
            queue = self._queues[source_id]
            if queue.full():
                try:
                    queue.get_nowait()
                except Empty:
                    pass
            queue.put_nowait(packet)

    def _packet(self, source_id: str, frame) -> FramePacket:
        self._sequences[source_id] += 1
        return FramePacket(
            source_id=source_id,
            frame=frame,
            metadata=self.sources[source_id].metadata,
            sequence=self._sequences[source_id],
            timestamp=time(),
        )

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
        return False
