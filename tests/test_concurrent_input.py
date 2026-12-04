"""Tests for independent live-source buffering without real cameras."""

import unittest

import numpy as np

from src.input.concurrent_multi_camera_source import ConcurrentMultiCameraSource
from src.input.video_source import VideoMetadata, VideoSource


class LiveFakeSource(VideoSource):
    is_live = True

    def __init__(self, frames):
        self.frames = list(frames)
        self.metadata = VideoMetadata(fps=30.0)
        self.opened = False

    def open(self):
        self.opened = True

    def read(self):
        if not self.frames:
            return None
        return self.frames.pop(0)

    def release(self):
        self.opened = False


class ConcurrentInputTests(unittest.TestCase):
    def test_live_sources_create_timestamped_packets_and_release(self):
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        source = ConcurrentMultiCameraSource({"a": LiveFakeSource([frame]), "b": LiveFakeSource([frame])})
        with source:
            packets = None
            for _ in range(10):
                packets = source.read()
                if packets:
                    break
            self.assertIsNotNone(packets)
            self.assertTrue(all(packet.timestamp > 0 for packet in packets.values()))
            self.assertTrue(all(packet.sequence == 1 for packet in packets.values()))
        self.assertFalse(source.sources["a"].opened)
        self.assertFalse(source.sources["b"].opened)

    def test_disconnected_live_source_updates_status_without_crashing_healthy_feed(self):
        class DisconnectingLiveSource(VideoSource):
            is_live = True

            def __init__(self):
                self.metadata = VideoMetadata(fps=30.0)
                self.opened = False

            def open(self):
                self.opened = True

            def read(self):
                raise RuntimeError("camera unplugged")

            def release(self):
                self.opened = False

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        source = ConcurrentMultiCameraSource({"healthy": LiveFakeSource([frame]), "broken": DisconnectingLiveSource()})
        with source:
            packets = None
            for _ in range(15):
                packets = source.read()
                if packets and source.status["broken"] == "disconnected":
                    break
            self.assertEqual(source.status["broken"], "disconnected")


if __name__ == "__main__":
    unittest.main()
