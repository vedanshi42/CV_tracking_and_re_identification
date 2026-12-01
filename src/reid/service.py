"""Coordinate crops, embeddings, aggregation, and global identity assignment."""

from typing import Optional, Sequence

import numpy as np

from src.tracking.tracker import TrackedObject

from .crop import extract_person_crop
from .embedding_aggregator import TrackEmbeddingAggregator
from .global_identity_manager import GlobalIdentityManager


class ReIDService:
    """Apply Re-ID to tracks without coupling detector or tracker code to it."""

    def __init__(
        self,
        embedder,
        aggregator: TrackEmbeddingAggregator,
        identity_manager: GlobalIdentityManager,
        min_crop_width: int = 16,
        min_crop_height: int = 32,
        min_track_embeddings: int = 3,
        new_identity_min_embeddings: int = 5,
        known_identity_min_embeddings: Optional[int] = None,
        face_embedder=None,
    ):
        if min_track_embeddings < 1 or new_identity_min_embeddings < min_track_embeddings:
            raise ValueError("new identity observations must be at least min_track_embeddings")
        self.embedder = embedder
        self.aggregator = aggregator
        self.identity_manager = identity_manager
        self.min_crop_width = int(min_crop_width)
        self.min_crop_height = int(min_crop_height)
        self.min_track_embeddings = int(min_track_embeddings)
        self.new_identity_min_embeddings = int(new_identity_min_embeddings)
        required_known = new_identity_min_embeddings if known_identity_min_embeddings is None else known_identity_min_embeddings
        self.known_identity_min_embeddings = max(int(required_known), self.min_track_embeddings)
        self.face_embedder = face_embedder

    def identify(
        self,
        camera_id: str,
        frame: np.ndarray,
        tracks: Sequence[TrackedObject],
        frame_sequence: int,
        timestamp: float,
    ) -> dict[int, int]:
        """Return known or newly assigned global IDs keyed by local track ID."""
        sampled_tracks, crops = [], []
        global_ids = {}
        for track in tracks:
            self.identity_manager.mark_track_active(camera_id, track.track_id, timestamp)
            known_id = self.identity_manager.global_id_for(camera_id, track.track_id)
            if known_id is not None:
                global_ids[track.track_id] = known_id
            if not self.aggregator.should_sample(camera_id, track.track_id, frame_sequence):
                continue
            crop = extract_person_crop(
                frame,
                track.bbox,
                min_width=self.min_crop_width,
                min_height=self.min_crop_height,
            )
            if crop is not None:
                sampled_tracks.append(track)
                crops.append(crop)

        for track, crop, embedding in zip(sampled_tracks, crops, self.embedder.embed(crops)):
            representative = self.aggregator.add(
                camera_id,
                track.track_id,
                frame_sequence,
                embedding,
            )
            observation_count = self.aggregator.count(camera_id, track.track_id)
            if observation_count < self.known_identity_min_embeddings:
                continue
            assignment = self.identity_manager.assign(
                camera_id,
                track.track_id,
                representative,
                timestamp,
                allow_new_identity=observation_count >= self.new_identity_min_embeddings,
                face_embedding=self.face_embedder.embed(crop) if self.face_embedder is not None else None,
            )
            if assignment.global_id is not None:
                global_ids[track.track_id] = assignment.global_id
        return global_ids

    def close(self) -> None:
        """Close optional persistent identity storage."""
        store = self.identity_manager.store
        if store is not None:
            store.close()
