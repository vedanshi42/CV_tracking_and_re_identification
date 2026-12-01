# Identity matching

The identity manager compares normalized OSNet track embeddings with cosine
similarity. It records `MATCH`, `NEW_IDENTITY`, `AMBIGUOUS`,
`ACTIVE_IDENTITY_CONFLICT`, `MATCH_DEFERRED`, and `INSUFFICIENT_OBSERVATIONS`
decisions with candidate and similarity diagnostics.

The current matching flow waits for `min_track_embeddings`, then may defer new
identity creation until `new_identity_min_embeddings`. This reduces premature
Global IDs for short or poor tracks. A match remains a visual similarity
hypothesis; it is not guaranteed identification.

Optional camera topology rejects a configured camera transition only when its
observed travel time falls outside the configured range. Missing topology never
blocks a match.
