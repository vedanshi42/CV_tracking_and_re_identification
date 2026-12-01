"""Explainable, conservative matching between local tracks and Global IDs."""

from collections import deque
from dataclasses import dataclass, field
import logging
from time import time
from typing import Optional

import numpy as np

from .embedding_aggregator import normalize_embedding

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class IdentityObservation:
    camera_id: str
    local_track_id: int
    timestamp: float
    similarity: Optional[float]
    decision: str


@dataclass(frozen=True)
class MatchDiagnostic:
    camera_id: str
    local_track_id: int
    candidate_global_id: Optional[int]
    best_similarity: Optional[float]
    second_similarity: Optional[float]
    margin: Optional[float]
    threshold: float
    decision: str
    reason: str
    face_similarity: Optional[float] = None
    face_available: bool = False


@dataclass
class GlobalIdentity:
    global_id: int
    embedding: np.ndarray
    created_timestamp: float
    face_embedding: Optional[np.ndarray] = None
    local_tracks: set[tuple[str, int]] = field(default_factory=set)
    camera_ids: set[str] = field(default_factory=set)
    last_seen_timestamp: float = 0.0
    observations: deque[IdentityObservation] = field(default_factory=lambda: deque(maxlen=100))


@dataclass(frozen=True)
class IdentityAssignment:
    global_id: Optional[int]
    status: str
    similarity: Optional[float] = None
    diagnostic: Optional[MatchDiagnostic] = None


class GlobalIdentityManager:
    """Maintain a Global-ID gallery without silently forcing weak matches."""

    def __init__(
        self,
        match_threshold: float = 0.70,
        ambiguity_margin: float = 0.03,
        allow_simultaneous_cross_camera: bool = False,
        active_track_timeout_seconds: float = 2.0,
        history_size: int = 100,
        store=None,
        transition_validator=None,
        face_match_threshold: float = 0.45,
        face_model_name: str = "sface",
    ):
        if not -1.0 <= match_threshold <= 1.0:
            raise ValueError("match_threshold must be between -1 and 1")
        if ambiguity_margin < 0.0 or active_track_timeout_seconds < 0.0:
            raise ValueError("ambiguity_margin and timeout must be non-negative")
        self.match_threshold = float(match_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.allow_simultaneous_cross_camera = bool(allow_simultaneous_cross_camera)
        self.active_track_timeout_seconds = float(active_track_timeout_seconds)
        self.history_size = int(history_size)
        self.store = store
        self.transition_validator = transition_validator
        self.face_match_threshold = float(face_match_threshold)
        self.face_model_name = face_model_name
        self.identities: dict[int, GlobalIdentity] = {}
        self.local_to_global: dict[tuple[str, int], int] = {}
        self._active_tracks: dict[tuple[str, int], float] = {}
        self._diagnostics = deque(maxlen=500)
        self._next_global_id = 1
        if store is not None:
            self._restore_store()

    def mark_track_active(
        self, camera_id: str, local_track_id: int, timestamp: Optional[float] = None
    ) -> None:
        """Refresh liveness on every active local-track frame, not only Re-ID samples."""
        now = time() if timestamp is None else float(timestamp)
        self._prune_active_tracks(now)
        self._active_tracks[(camera_id, int(local_track_id))] = now

    def assign(
        self,
        camera_id: str,
        local_track_id: int,
        embedding: np.ndarray,
        timestamp: Optional[float] = None,
        allow_new_identity: bool = True,
        face_embedding: Optional[np.ndarray] = None,
    ) -> IdentityAssignment:
        """Match a local track, defer uncertain matches, or create an identity."""
        now = time() if timestamp is None else float(timestamp)
        key = (camera_id, int(local_track_id))
        feature = normalize_embedding(embedding)
        self.mark_track_active(camera_id, local_track_id, now)

        face_feature = normalize_embedding(face_embedding) if face_embedding is not None else None
        existing_id = self.local_to_global.get(key)
        if existing_id is not None:
            return self._record_assignment(existing_id, key, feature, now, "EXISTING", None, face_embedding=face_feature)

        candidates = self._rank_candidates(feature)
        best_id = candidates[0][0] if candidates else None
        best_similarity = candidates[0][1] if candidates else None
        second_similarity = candidates[1][1] if len(candidates) > 1 else None
        margin = best_similarity - second_similarity if second_similarity is not None else None
        face_id, face_similarity = self._best_face_candidate(face_feature)
        candidate_face_similarity = self._face_similarity(best_id, face_feature)
        if face_id is not None and face_similarity >= self.face_match_threshold:
            if best_similarity is not None and best_similarity >= self.match_threshold and face_id != best_id:
                return self._defer(key, best_id, best_similarity, second_similarity, margin, "FACE_BODY_CONFLICT")
            if best_similarity is None or best_similarity < self.match_threshold:
                if self._conflicts_with_active_track(face_id, key):
                    return self._defer(key, face_id, face_similarity, None, None, "ACTIVE_IDENTITY_CONFLICT", face_similarity, True)
                return self._record_assignment(face_id, key, feature, now, "FACE_MATCH", face_similarity, face_embedding=face_feature, face_similarity=face_similarity, face_available=True)

        if not candidates:
            if allow_new_identity:
                return self._create_identity(key, feature, now, "NEW_IDENTITY", None, face_embedding=face_feature)
            return self._defer(key, best_id, best_similarity, second_similarity, margin, "INSUFFICIENT_OBSERVATIONS", face_similarity, face_feature is not None)
        if best_similarity < self.match_threshold:
            if allow_new_identity:
                return self._create_identity(key, feature, now, "NEW_IDENTITY", best_similarity, face_embedding=face_feature)
            return self._defer(key, best_id, best_similarity, second_similarity, margin, "MATCH_DEFERRED", face_similarity, face_feature is not None)
        if margin is not None and margin < self.ambiguity_margin:
            return self._defer(key, best_id, best_similarity, second_similarity, margin, "AMBIGUOUS", face_similarity, face_feature is not None)
        if self._conflicts_with_active_track(best_id, key):
            return self._defer(
                key, best_id, best_similarity, second_similarity, margin, "ACTIVE_IDENTITY_CONFLICT", face_similarity, face_feature is not None
            )
        if face_feature is not None and self.identities[best_id].face_embedding is not None and candidate_face_similarity < self.face_match_threshold:
            return self._defer(key, best_id, best_similarity, second_similarity, margin, "FACE_BODY_CONFLICT", candidate_face_similarity, True)
        topology_decision = self._validate_transition(best_id, camera_id, now)
        if topology_decision is not None and not topology_decision.allowed:
            return self._defer(
                key, best_id, best_similarity, second_similarity, margin, "TOPOLOGY_CONFLICT", face_similarity, face_feature is not None
            )
        return self._record_assignment(
            best_id, key, feature, now, "MATCH", best_similarity, second_similarity, margin, face_embedding=face_feature, face_similarity=candidate_face_similarity, face_available=face_feature is not None
        )

    def global_id_for(self, camera_id: str, local_track_id: int) -> Optional[int]:
        return self.local_to_global.get((camera_id, int(local_track_id)))

    def recent_diagnostics(self, limit: int = 50) -> list[MatchDiagnostic]:
        return list(self._diagnostics)[-max(0, int(limit)) :]

    def reset(self) -> None:
        self.identities.clear()
        self.local_to_global.clear()
        self._active_tracks.clear()
        self._diagnostics.clear()
        self._next_global_id = 1
        if self.store is not None:
            self.store.reset()

    def _create_identity(
        self,
        local_key: tuple[str, int],
        feature: np.ndarray,
        timestamp: float,
        decision: str,
        similarity: Optional[float],
        second_similarity: Optional[float] = None,
        margin: Optional[float] = None,
        face_embedding: Optional[np.ndarray] = None,
        face_similarity: Optional[float] = None,
        face_available: bool = False,
    ) -> IdentityAssignment:
        global_id = self._next_global_id
        self._next_global_id += 1
        self.identities[global_id] = GlobalIdentity(
            global_id=global_id,
            embedding=feature.copy(),
            created_timestamp=timestamp,
            last_seen_timestamp=timestamp,
            observations=deque(maxlen=self.history_size), face_embedding=face_embedding.copy() if face_embedding is not None else None,
        )
        return self._record_assignment(
            global_id,
            local_key,
            feature,
            timestamp,
            decision,
            similarity,
            second_similarity,
            margin,
            face_embedding=face_embedding, face_similarity=face_similarity, face_available=face_available,
        )

    def _record_assignment(
        self,
        global_id: int,
        local_key: tuple[str, int],
        feature: np.ndarray,
        timestamp: float,
        decision: str,
        similarity: Optional[float],
        second_similarity: Optional[float] = None,
        margin: Optional[float] = None,
        face_embedding: Optional[np.ndarray] = None,
        face_similarity: Optional[float] = None,
        face_available: bool = False,
    ) -> IdentityAssignment:
        identity = self.identities[global_id]
        identity.embedding = normalize_embedding(identity.embedding + feature)
        if face_embedding is not None:
            identity.face_embedding = face_embedding.copy() if identity.face_embedding is None else normalize_embedding(identity.face_embedding + face_embedding)
        identity.local_tracks.add(local_key)
        identity.camera_ids.add(local_key[0])
        identity.last_seen_timestamp = timestamp
        diagnostic = self._diagnostic(
            local_key, global_id, similarity, second_similarity, margin, decision, "local association updated", face_similarity, face_available
        )
        observation = IdentityObservation(
            local_key[0], local_key[1], timestamp, similarity, decision
        )
        identity.observations.append(observation)
        self.local_to_global[local_key] = global_id
        self._active_tracks[local_key] = timestamp
        if self.store is not None:
            self.store.save_identity(identity, identity.created_timestamp)
            self.store.save_association(
                local_key[0], local_key[1], global_id, timestamp, decision, similarity
            )
            self.store.save_observation(global_id, observation, diagnostic)
            if identity.face_embedding is not None:
                self.store.save_face_embedding(global_id, identity.face_embedding, self.face_model_name, timestamp)
        return IdentityAssignment(global_id, decision, similarity, diagnostic)

    def _defer(
        self,
        local_key: tuple[str, int],
        candidate_global_id: Optional[int],
        best_similarity: Optional[float],
        second_similarity: Optional[float],
        margin: Optional[float],
        decision: str,
        face_similarity: Optional[float] = None,
        face_available: bool = False,
    ) -> IdentityAssignment:
        diagnostic = self._diagnostic(
            local_key,
            candidate_global_id,
            best_similarity,
            second_similarity,
            margin,
            decision,
            "awaiting more evidence" if decision == "MATCH_DEFERRED" else "match was not safe", face_similarity, face_available,
        )
        return IdentityAssignment(None, decision, best_similarity, diagnostic)

    def _diagnostic(
        self,
        local_key: tuple[str, int],
        candidate_global_id: Optional[int],
        best_similarity: Optional[float],
        second_similarity: Optional[float],
        margin: Optional[float],
        decision: str,
        reason: str,
        face_similarity: Optional[float] = None,
        face_available: bool = False,
    ) -> MatchDiagnostic:
        diagnostic = MatchDiagnostic(
            camera_id=local_key[0],
            local_track_id=local_key[1],
            candidate_global_id=candidate_global_id,
            best_similarity=best_similarity,
            second_similarity=second_similarity,
            margin=margin,
            threshold=self.match_threshold,
            decision=decision,
            reason=reason,
            face_similarity=face_similarity,
            face_available=face_available,
        )
        self._diagnostics.append(diagnostic)
        LOGGER.info(
            "identity_decision=%s camera=%s local_track=%s candidate=%s best=%s second=%s margin=%s threshold=%.3f face_available=%s face_similarity=%s reason=%s",
            decision,
            diagnostic.camera_id,
            diagnostic.local_track_id,
            diagnostic.candidate_global_id,
            diagnostic.best_similarity,
            diagnostic.second_similarity,
            diagnostic.margin,
            diagnostic.threshold,
            diagnostic.face_available,
            diagnostic.face_similarity,
            diagnostic.reason,
        )
        return diagnostic

    def _rank_candidates(self, feature: np.ndarray) -> list[tuple[int, float]]:
        return sorted(
            ((global_id, float(np.dot(feature, identity.embedding))) for global_id, identity in self.identities.items()),
            key=lambda candidate: candidate[1],
            reverse=True,
        )

    def _best_face_candidate(self, feature: Optional[np.ndarray]) -> tuple[Optional[int], Optional[float]]:
        if feature is None:
            return None, None
        candidates = [(identity.global_id, float(np.dot(feature, identity.face_embedding))) for identity in self.identities.values() if identity.face_embedding is not None]
        return max(candidates, key=lambda item: item[1]) if candidates else (None, None)

    def _face_similarity(self, global_id: Optional[int], feature: Optional[np.ndarray]) -> Optional[float]:
        if global_id is None or feature is None or self.identities[global_id].face_embedding is None:
            return None
        return float(np.dot(feature, self.identities[global_id].face_embedding))

    def _conflicts_with_active_track(self, global_id: int, local_key: tuple[str, int]) -> bool:
        if self.allow_simultaneous_cross_camera:
            return False
        return any(
            tracked_key != local_key and tracked_key in self._active_tracks
            for tracked_key in self.identities[global_id].local_tracks
        )

    def _validate_transition(self, global_id: int, destination_camera: str, timestamp: float):
        if self.transition_validator is None:
            return None
        observations = self.identities[global_id].observations
        if not observations:
            return None
        previous = observations[-1]
        return self.transition_validator.validate(
            previous.camera_id, destination_camera, timestamp - previous.timestamp
        )

    def _prune_active_tracks(self, now: float) -> None:
        for key, last_seen in tuple(self._active_tracks.items()):
            if now - last_seen > self.active_track_timeout_seconds:
                del self._active_tracks[key]

    def _restore_store(self) -> None:
        for record in self.store.load_identities():
            global_id = int(record["global_id"])
            self.identities[global_id] = GlobalIdentity(
                global_id=global_id,
                embedding=normalize_embedding(record["embedding"]),
                created_timestamp=float(record["created_at"]),
                last_seen_timestamp=float(record["last_seen_at"]),
                observations=deque(maxlen=self.history_size),
            )
        for global_id, record in self.store.load_face_embeddings().items():
            if global_id in self.identities:
                self.identities[global_id].face_embedding = normalize_embedding(record["embedding"])
        # Associations are retained in SQLite as history, but deliberately are
        # not restored as live mappings. ByteTrack local IDs restart from small
        # numbers on every application launch, so restoring camera_1/L:1 -> G:1
        # could assign a previous person's identity to a new person instantly.
        if self.identities:
            self._next_global_id = max(self.identities) + 1
