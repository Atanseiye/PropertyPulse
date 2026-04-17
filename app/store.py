from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading


@dataclass(slots=True)
class StoredPrediction:
    request_id: str
    created_at: str
    source: str
    regime: str
    features: dict[str, float]
    predicted_price: float
    actual_price: float | None
    feedback_at: str | None


class DuplicateFeedbackError(Exception):
    pass


class PredictionStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    request_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    predicted_price REAL NOT NULL,
                    actual_price REAL,
                    feedback_at TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_predictions_feedback
                ON predictions (feedback_at)
                """
            )
            connection.commit()

    def create_prediction(
        self,
        request_id: str,
        created_at: str,
        source: str,
        regime: str,
        features: dict[str, float],
        predicted_price: float,
    ) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO predictions (
                    request_id,
                    created_at,
                    source,
                    regime,
                    features_json,
                    predicted_price
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    created_at,
                    source,
                    regime,
                    json.dumps(features, sort_keys=True),
                    predicted_price,
                ),
            )
            connection.commit()

    def attach_feedback(
        self,
        request_id: str,
        actual_price: float,
        feedback_at: str,
    ) -> StoredPrediction | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM predictions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None
            if row["feedback_at"] is not None:
                raise DuplicateFeedbackError(
                    f"Feedback already linked for request_id: {request_id}"
                )

            connection.execute(
                """
                UPDATE predictions
                SET actual_price = ?, feedback_at = ?
                WHERE request_id = ?
                """,
                (actual_price, feedback_at, request_id),
            )
            connection.commit()

        return StoredPrediction(
            request_id=row["request_id"],
            created_at=row["created_at"],
            source=row["source"],
            regime=row["regime"],
            features=json.loads(row["features_json"]),
            predicted_price=float(row["predicted_price"]),
            actual_price=actual_price,
            feedback_at=feedback_at,
        )

    def counts(self) -> dict[str, int]:
        with self._connect() as connection:
            total_predictions = connection.execute(
                "SELECT COUNT(*) AS count FROM predictions"
            ).fetchone()["count"]
            pending_feedback = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM predictions
                WHERE feedback_at IS NULL
                """
            ).fetchone()["count"]

        return {
            "total_predictions": int(total_predictions),
            "pending_feedback": int(pending_feedback),
            "feedback_linked": int(total_predictions - pending_feedback),
        }
