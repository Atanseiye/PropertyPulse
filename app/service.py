from __future__ import annotations

from datetime import datetime, timezone
import json
import time
import uuid

from fastapi import FastAPI, HTTPException, Response
from joblib import load
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import FEATURE_BOUNDS, FEATURE_NAMES, ensure_runtime_directories, load_settings
from app.logging_utils import get_json_logger
from app.monitoring import ModelMonitor
from app.store import DuplicateFeedbackError, PredictionStore
from app.training import train_and_serialize


class PredictionRequest(BaseModel):
    square_feet: float = Field(..., ge=300.0, le=6000.0)
    bedrooms: float = Field(..., ge=1.0, le=10.0)
    bathrooms: float = Field(..., ge=1.0, le=8.0)
    age_years: float = Field(..., ge=0.0, le=150.0)
    distance_to_city_km: float = Field(..., ge=0.0, le=100.0)
    source: str = Field(default="external")
    regime: str = Field(default="baseline")

    def feature_map(self) -> dict[str, float]:
        return {
            "square_feet": self.square_feet,
            "bedrooms": self.bedrooms,
            "bathrooms": self.bathrooms,
            "age_years": self.age_years,
            "distance_to_city_km": self.distance_to_city_km,
        }


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    predicted_price: float
    model_version: str
    received_at: str


class FeedbackRequest(BaseModel):
    request_id: str
    actual_price: float = Field(..., gt=0.0)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_app() -> FastAPI:
    settings = load_settings()
    ensure_runtime_directories(settings)

    if not settings.model_path.exists() or not settings.baseline_path.exists():
        train_and_serialize()

    model_bundle = load(settings.model_path)
    baseline = json.loads(settings.baseline_path.read_text(encoding="utf-8"))
    feature_names = model_bundle["feature_names"]
    if feature_names != FEATURE_NAMES:
        raise RuntimeError("Model artifact feature names do not match service feature order.")

    model = model_bundle["model"]
    store = PredictionStore(settings.db_path)
    monitor = ModelMonitor(
        baseline=baseline,
        window_size=settings.live_window_size,
    )
    logger = get_json_logger(settings.service_name, settings.service_log_path)

    app = FastAPI(
        title="House Price Monitoring Demo",
        version=baseline["trained_at"],
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        counts = store.counts()
        return {
            "status": "ok",
            "service": settings.service_name,
            "model_version": baseline["trained_at"],
            "store": counts,
            "training_metrics": baseline["training_metrics"],
        }

    @app.get("/monitoring/summary")
    def monitoring_summary() -> dict[str, object]:
        counts = store.counts()
        return {
            "model_version": baseline["trained_at"],
            "feature_names": feature_names,
            "drift_alert_threshold": 2.5,
            "live_window_size": settings.live_window_size,
            "store": counts,
            "training_metrics": baseline["training_metrics"],
        }

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        started = time.perf_counter()
        features = payload.feature_map()

        for feature, (low, high) in FEATURE_BOUNDS.items():
            value = features[feature]
            if value < low or value > high:
                monitor.observe_quality_violation(feature)

        feature_vector = np.array(
            [[features[name] for name in feature_names]],
            dtype=float,
        )
        predicted_price = round(float(model.predict(feature_vector)[0]), 2)

        request_id = str(uuid.uuid4())
        received_at = _utc_now()
        store.create_prediction(
            request_id=request_id,
            created_at=received_at,
            source=payload.source,
            regime=payload.regime,
            features=features,
            predicted_price=predicted_price,
        )

        pending_feedback = store.counts()["pending_feedback"]
        latency_seconds = time.perf_counter() - started
        monitor.observe_prediction(
            features=features,
            predicted_price=predicted_price,
            latency_seconds=latency_seconds,
            source=payload.source,
            regime=payload.regime,
            pending_feedback=pending_feedback,
        )
        logger.info(
            "prediction accepted",
            extra={
                "request_id": request_id,
                "source": payload.source,
                "regime": payload.regime,
                "predicted_price": predicted_price,
                "pending_feedback": pending_feedback,
            },
        )

        return PredictionResponse(
            request_id=request_id,
            predicted_price=predicted_price,
            model_version=baseline["trained_at"],
            received_at=received_at,
        )

    @app.post("/feedback")
    def feedback(payload: FeedbackRequest) -> dict[str, object]:
        feedback_at = _utc_now()
        try:
            record = store.attach_feedback(
                request_id=payload.request_id,
                actual_price=payload.actual_price,
                feedback_at=feedback_at,
            )
        except DuplicateFeedbackError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            ) from error

        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown request_id: {payload.request_id}",
            )

        pending_feedback = store.counts()["pending_feedback"]
        residual = monitor.observe_feedback(
            predicted_price=record.predicted_price,
            actual_price=payload.actual_price,
            regime=record.regime,
            pending_feedback=pending_feedback,
        )
        absolute_error = round(abs(residual), 2)
        logger.info(
            "feedback matched",
            extra={
                "request_id": payload.request_id,
                "regime": record.regime,
                "actual_price": payload.actual_price,
                "absolute_error": absolute_error,
                "pending_feedback": pending_feedback,
            },
        )

        return {
            "request_id": payload.request_id,
            "predicted_price": record.predicted_price,
            "actual_price": payload.actual_price,
            "absolute_error": absolute_error,
            "residual": round(residual, 2),
            "feedback_at": feedback_at,
        }

    return app
