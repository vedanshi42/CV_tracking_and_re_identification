# Limitations

- Global IDs are appearance-based estimates, not proof of identity.
- OSNet can fail under poor crops, lighting changes, uniforms, occlusion, and
  camera colour differences.
- Current topology rules are simple time constraints.
- Occupancy is per camera zone. Global IDs are reported but are not used to
  deduplicate people across different camera zones automatically.
- Crowd status is an occupancy rule, not physical crowd-density estimation
  unless a zone area is configured.
- Face recognition and a dashboard remain optional future integrations. They
  are not enabled because no approved face-model assets or dashboard runtime are
  currently configured.
