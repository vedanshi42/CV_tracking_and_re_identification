"""SQLite persistence for anonymous Global IDs and body embeddings."""

import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np


class SQLiteIdentityStore:
    """Persist the body-Re-ID gallery without storing names or face images."""

    def __init__(self, database_path: str):
        path = Path(database_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self._create_schema()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS identities (
                global_id INTEGER PRIMARY KEY,
                created_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                status TEXT NOT NULL,
                observation_count INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dimension INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS associations (
                camera_id TEXT NOT NULL,
                local_track_id INTEGER NOT NULL,
                global_id INTEGER NOT NULL,
                associated_at REAL NOT NULL,
                method TEXT NOT NULL,
                body_similarity REAL,
                PRIMARY KEY (camera_id, local_track_id),
                FOREIGN KEY (global_id) REFERENCES identities(global_id)
            );
            CREATE TABLE IF NOT EXISTS observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                global_id INTEGER NOT NULL,
                camera_id TEXT NOT NULL,
                local_track_id INTEGER NOT NULL,
                observed_at REAL NOT NULL,
                decision TEXT NOT NULL,
                body_similarity REAL,
                second_similarity REAL,
                similarity_margin REAL,
                FOREIGN KEY (global_id) REFERENCES identities(global_id)
            );
            CREATE TABLE IF NOT EXISTS face_embeddings (
                global_id INTEGER PRIMARY KEY,
                model_name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                embedding_dimension INTEGER NOT NULL,
                updated_at REAL NOT NULL,
                FOREIGN KEY (global_id) REFERENCES identities(global_id)
            );
            CREATE TABLE IF NOT EXISTS face_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                global_id INTEGER NOT NULL,
                camera_id TEXT NOT NULL,
                local_track_id INTEGER NOT NULL,
                observed_at REAL NOT NULL,
                face_similarity REAL,
                decision TEXT NOT NULL,
                FOREIGN KEY (global_id) REFERENCES identities(global_id)
            );
            CREATE TABLE IF NOT EXISTS assignment_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                local_track_id INTEGER NOT NULL,
                global_id INTEGER NOT NULL,
                observed_at REAL NOT NULL,
                decision TEXT NOT NULL,
                lifecycle TEXT NOT NULL,
                gallery_updated INTEGER NOT NULL,
                support_count INTEGER NOT NULL,
                contradiction_count INTEGER NOT NULL,
                body_similarity REAL,
                face_similarity REAL,
                FOREIGN KEY (global_id) REFERENCES identities(global_id)
            );
            """
        )
        self.connection.commit()

    def save_identity(self, identity, created_at: float) -> None:
        embedding = np.asarray(identity.embedding, dtype=np.float32).reshape(-1)
        self.connection.execute(
            """
            INSERT INTO identities (
                global_id, created_at, last_seen_at, status, observation_count,
                embedding, embedding_dimension
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(global_id) DO UPDATE SET
                last_seen_at=excluded.last_seen_at,
                status=excluded.status,
                observation_count=excluded.observation_count,
                embedding=excluded.embedding,
                embedding_dimension=excluded.embedding_dimension
            """,
            (
                identity.global_id,
                created_at,
                identity.last_seen_timestamp,
                "active",
                len(identity.observations),
                embedding.tobytes(),
                embedding.size,
            ),
        )
        self.connection.commit()

    def save_association(
        self,
        camera_id: str,
        local_track_id: int,
        global_id: int,
        timestamp: float,
        method: str,
        body_similarity: float | None,
    ) -> None:
        self.connection.execute(
            """
            INSERT INTO associations (
                camera_id, local_track_id, global_id, associated_at, method, body_similarity
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(camera_id, local_track_id) DO UPDATE SET
                global_id=excluded.global_id,
                associated_at=excluded.associated_at,
                method=excluded.method,
                body_similarity=excluded.body_similarity
            """,
            (camera_id, local_track_id, global_id, timestamp, method, body_similarity),
        )
        self.connection.commit()

    def save_observation(self, global_id: int, observation, diagnostic) -> None:
        self.connection.execute(
            """
            INSERT INTO observations (
                global_id, camera_id, local_track_id, observed_at, decision,
                body_similarity, second_similarity, similarity_margin
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                global_id,
                observation.camera_id,
                observation.local_track_id,
                observation.timestamp,
                diagnostic.decision,
                diagnostic.best_similarity,
                diagnostic.second_similarity,
                diagnostic.margin,
            ),
        )
        self.connection.commit()

    def save_face_embedding(self, global_id: int, embedding: np.ndarray, model_name: str, timestamp: float) -> None:
        feature = np.asarray(embedding, dtype=np.float32).reshape(-1)
        self.connection.execute(
            """INSERT INTO face_embeddings (global_id, model_name, embedding, embedding_dimension, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(global_id) DO UPDATE SET model_name=excluded.model_name,
                embedding=excluded.embedding, embedding_dimension=excluded.embedding_dimension, updated_at=excluded.updated_at""",
            (global_id, model_name, feature.tobytes(), feature.size, timestamp),
        )
        self.connection.commit()

    def save_assignment_event(self, camera_id: str, local_track_id: int, global_id: int, timestamp: float, diagnostic) -> None:
        self.connection.execute(
            """INSERT INTO assignment_events (
                camera_id, local_track_id, global_id, observed_at, decision, lifecycle,
                gallery_updated, support_count, contradiction_count, body_similarity, face_similarity
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (camera_id, local_track_id, global_id, timestamp, diagnostic.decision,
             diagnostic.assignment_lifecycle, int(diagnostic.gallery_updated),
             diagnostic.support_count, diagnostic.contradiction_count,
             diagnostic.best_similarity, diagnostic.face_similarity),
        )
        self.connection.commit()

    def load_face_embeddings(self) -> dict[int, dict]:
        rows = self.connection.execute("SELECT * FROM face_embeddings").fetchall()
        return {
            row["global_id"]: dict(row) | {"embedding": np.frombuffer(row["embedding"], dtype=np.float32).copy()}
            for row in rows if row["embedding_dimension"] > 0
        }

    def load_identities(self) -> list[dict]:
        rows = self.connection.execute("SELECT * FROM identities ORDER BY global_id").fetchall()
        records = []
        for row in rows:
            embedding = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            if embedding.size != row["embedding_dimension"]:
                continue
            records.append(dict(row) | {"embedding": embedding})
        return records

    def load_associations(self) -> list[dict]:
        rows = self.connection.execute("SELECT * FROM associations").fetchall()
        return [dict(row) for row in rows]

    def reset(self) -> None:
        self.connection.executescript(
            "DELETE FROM assignment_events; DELETE FROM face_observations; DELETE FROM face_embeddings; DELETE FROM observations; DELETE FROM associations; DELETE FROM identities;"
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
