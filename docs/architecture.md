# Architecture

```text
Source -> FramePacket -> YOLO -> ByteTrack -> optional OSNet Re-ID
       -> ZoneManager -> CrowdAnalyzer -> annotation/output
```

`CVPersonDetectionPipeline` coordinates modules but does not contain the model
or geometry logic. Sources provide frames, YOLO detects people, ByteTrack gives
camera-local IDs, OSNet may give Global IDs, and zones use visible local tracks
for occupancy.

For live webcams and streams, `ConcurrentMultiCameraSource` can capture feeds
independently with short latest-frame buffers. Recorded file sources remain
sequential to preserve every frame.
