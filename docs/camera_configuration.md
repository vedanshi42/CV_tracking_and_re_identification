# Camera configuration

Set `input.sources` in `configs/default.yaml`. Use `video_file`, `webcam`, or
`stream`, and give every feed a unique ID. Set `concurrent_live_sources: true`
to capture webcams and streams independently. `live_buffer_size` is deliberately
small so a slow CV pipeline prefers a recent live frame over accumulated delay.

Capture timestamps are retained in `FramePacket`. This is lightweight
timestamp-aware capture, not hardware synchronization.
