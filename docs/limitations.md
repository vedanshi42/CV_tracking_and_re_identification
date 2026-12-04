# Limitations

- Global IDs are appearance-based estimates, not proof of identity.
- OSNet can fail under poor crops, lighting changes, uniforms, occlusion, and
  camera colour differences.
- Current topology rules are simple time constraints.
- Occupancy is per camera zone. Global IDs are reported but are not used to
  deduplicate people across different camera zones automatically.
- Crowd status is an occupancy rule, not physical crowd-density estimation
  unless a zone area is configured.
- YuNet/SFace is optional and enabled by default only when both local ONNX
  model files configured in `default.yaml` are present. Missing files stop
  startup with an explanatory error; face matching should not be treated as
  identity proof.
- The OpenCV monitoring board is a local display, not a web dashboard. It has
  no authentication, remote access, or historical analytics view.
- The optional CLIP/OpenCLIP snapshot search is offline and manual: snapshots
  and their manifest are supplied by the user. It does not create snapshots,
  identify people, or run in the live processing loop.
- The Re-ID evaluator is a small manually labelled sample check, not evidence
  of production accuracy. Its ground-truth JSON must never be used by live
  matching.
