from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time

import numpy as np
import requests

from app.config import ensure_runtime_directories, load_settings
from app.data import BASELINE_REGIME, SHIFTED_REGIME, generate_stream_event
from app.logging_utils import get_json_logger


@dataclass(slots=True)
class PendingFeedback:
    request_id: str
    actual_price: float
    regime: str


@dataclass(slots=True)
class SimulationResult:
    predictions_sent: int
    feedback_sent: int
    average_absolute_error: float
    api_url: str


def _post_json(
    session: requests.Session,
    url: str,
    payload: dict[str, object],
) -> dict[str, object]:
    response = session.post(url, json=payload, timeout=10)
    response.raise_for_status()
    return response.json()


def run_simulation(
    api_url: str,
    request_count: int = 240,
    interval_seconds: float = 0.5,
    drift_after: int = 120,
    feedback_delay: int = 8,
    seed: int = 7,
) -> SimulationResult:
    settings = load_settings()
    ensure_runtime_directories(settings)
    logger = get_json_logger("house-price-simulator", settings.simulator_log_path)

    rng = np.random.default_rng(seed)
    pending_feedback: deque[PendingFeedback] = deque()
    predictions_sent = 0
    feedback_sent = 0
    accumulated_absolute_error = 0.0
    api_root = api_url.rstrip("/")

    with requests.Session() as session:
        for index in range(request_count):
            regime = SHIFTED_REGIME if index >= drift_after else BASELINE_REGIME
            event = generate_stream_event(rng, regime)
            prediction_payload = {
                **event.features,
                "source": "simulator",
                "regime": regime.name,
            }
            prediction = _post_json(
                session,
                f"{api_root}/predict",
                prediction_payload,
            )
            predictions_sent += 1
            pending_feedback.append(
                PendingFeedback(
                    request_id=prediction["request_id"],
                    actual_price=event.actual_price,
                    regime=regime.name,
                )
            )
            logger.info(
                "prediction submitted",
                extra={
                    "request_id": prediction["request_id"],
                    "phase": regime.name,
                    "predicted_price": prediction["predicted_price"],
                },
            )

            if len(pending_feedback) > feedback_delay:
                absolute_error = _flush_feedback(session, api_root, pending_feedback)
                feedback_sent += 1
                accumulated_absolute_error += absolute_error

            if interval_seconds > 0.0:
                time.sleep(interval_seconds)

        while pending_feedback:
            absolute_error = _flush_feedback(session, api_root, pending_feedback)
            feedback_sent += 1
            accumulated_absolute_error += absolute_error

    average_absolute_error = (
        round(accumulated_absolute_error / feedback_sent, 2)
        if feedback_sent
        else 0.0
    )
    logger.info(
        "simulation completed",
        extra={
            "source": "simulator",
            "pending_feedback": 0,
            "absolute_error": average_absolute_error,
        },
    )
    return SimulationResult(
        predictions_sent=predictions_sent,
        feedback_sent=feedback_sent,
        average_absolute_error=average_absolute_error,
        api_url=api_root,
    )


def _flush_feedback(
    session: requests.Session,
    api_root: str,
    pending_feedback: deque[PendingFeedback],
) -> float:
    item = pending_feedback.popleft()
    feedback = _post_json(
        session,
        f"{api_root}/feedback",
        {
            "request_id": item.request_id,
            "actual_price": item.actual_price,
        },
    )
    return float(feedback["absolute_error"])
