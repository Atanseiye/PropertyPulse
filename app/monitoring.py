from __future__ import annotations

from collections import deque
from datetime import datetime

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

from app.config import FEATURE_NAMES


PREDICTION_REQUESTS = Counter(
    "house_price_prediction_requests_total",
    "Accepted prediction requests grouped by source and regime.",
    ("source", "regime", "status"),
)
PREDICTION_LATENCY = Histogram(
    "house_price_prediction_latency_seconds",
    "End-to-end prediction latency in seconds.",
    ("source", "regime"),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0),
)
PREDICTION_VALUE = Histogram(
    "house_price_prediction_value_dollars",
    "Distribution of predicted house prices.",
    ("regime",),
    buckets=(
        50000.0,
        100000.0,
        150000.0,
        200000.0,
        300000.0,
        400000.0,
        500000.0,
        700000.0,
        900000.0,
        1200000.0,
    ),
)
LAST_PREDICTION = Gauge(
    "house_price_last_prediction_dollars",
    "Most recent predicted house price.",
)
PENDING_FEEDBACK = Gauge(
    "house_price_pending_feedback",
    "Number of predictions waiting for ground-truth feedback.",
)
FEEDBACK_EVENTS = Counter(
    "house_price_feedback_events_total",
    "Feedback events linked back to prior predictions.",
    ("regime", "status"),
)
ABSOLUTE_ERROR = Histogram(
    "house_price_absolute_error_dollars",
    "Absolute prediction error after delayed feedback arrives.",
    ("regime",),
    buckets=(
        1000.0,
        5000.0,
        10000.0,
        20000.0,
        40000.0,
        80000.0,
        160000.0,
        320000.0,
    ),
)
RUNNING_MAE = Gauge(
    "house_price_running_mae_dollars",
    "Sliding-window mean absolute error.",
)
RUNNING_BIAS = Gauge(
    "house_price_running_bias_dollars",
    "Sliding-window signed bias, where positive values mean under-prediction.",
)
LIVE_FEATURE_MEAN = Gauge(
    "house_price_feature_live_mean",
    "Sliding-window live mean for each feature.",
    ("feature",),
)
LIVE_FEATURE_STD = Gauge(
    "house_price_feature_live_std",
    "Sliding-window live standard deviation for each feature.",
    ("feature",),
)
BASELINE_FEATURE_MEAN = Gauge(
    "house_price_feature_baseline_mean",
    "Training baseline mean for each feature.",
    ("feature",),
)
BASELINE_FEATURE_STD = Gauge(
    "house_price_feature_baseline_std",
    "Training baseline standard deviation for each feature.",
    ("feature",),
)
FEATURE_DRIFT_ZSCORE = Gauge(
    "house_price_feature_drift_zscore",
    "Absolute z-score drift between live and training feature means.",
    ("feature",),
)
TRAINING_METRIC = Gauge(
    "house_price_training_metric",
    "Static metrics captured at train time.",
    ("metric",),
)
TRAINED_AT = Gauge(
    "house_price_model_training_timestamp_seconds",
    "Unix timestamp of the current deployed model artifact.",
)
QUALITY_VIOLATIONS = Counter(
    "house_price_input_quality_violations_total",
    "Accepted requests that land outside the expected training feature bounds.",
    ("feature",),
)


class ModelMonitor:
    def __init__(self, baseline: dict[str, object], window_size: int) -> None:
        self.baseline = baseline
        self.window_size = window_size
        self.feature_windows = {
            feature: deque(maxlen=window_size) for feature in FEATURE_NAMES
        }
        self.absolute_errors: deque[float] = deque(maxlen=window_size)
        self.bias_window: deque[float] = deque(maxlen=window_size)
        self._seed_static_metrics()

    def _seed_static_metrics(self) -> None:
        feature_stats = self.baseline["feature_stats"]
        for feature in FEATURE_NAMES:
            stats = feature_stats[feature]
            BASELINE_FEATURE_MEAN.labels(feature=feature).set(stats["mean"])
            BASELINE_FEATURE_STD.labels(feature=feature).set(stats["std"])
            LIVE_FEATURE_MEAN.labels(feature=feature).set(stats["mean"])
            LIVE_FEATURE_STD.labels(feature=feature).set(0.0)
            FEATURE_DRIFT_ZSCORE.labels(feature=feature).set(0.0)

        for metric_name, metric_value in self.baseline["training_metrics"].items():
            TRAINING_METRIC.labels(metric=metric_name).set(metric_value)

        trained_at = self.baseline["trained_at"]
        TRAINED_AT.set(datetime.fromisoformat(trained_at).timestamp())
        PENDING_FEEDBACK.set(0.0)
        RUNNING_MAE.set(0.0)
        RUNNING_BIAS.set(0.0)

    def observe_prediction(
        self,
        features: dict[str, float],
        predicted_price: float,
        latency_seconds: float,
        source: str,
        regime: str,
        pending_feedback: int,
    ) -> None:
        PREDICTION_REQUESTS.labels(
            source=source,
            regime=regime,
            status="ok",
        ).inc()
        PREDICTION_LATENCY.labels(source=source, regime=regime).observe(
            latency_seconds
        )
        PREDICTION_VALUE.labels(regime=regime).observe(predicted_price)
        LAST_PREDICTION.set(predicted_price)
        PENDING_FEEDBACK.set(pending_feedback)
        self._update_feature_windows(features)

    def observe_feedback(
        self,
        predicted_price: float,
        actual_price: float,
        regime: str,
        pending_feedback: int,
    ) -> float:
        residual = actual_price - predicted_price
        absolute_error = abs(residual)
        FEEDBACK_EVENTS.labels(regime=regime, status="matched").inc()
        ABSOLUTE_ERROR.labels(regime=regime).observe(absolute_error)
        PENDING_FEEDBACK.set(pending_feedback)

        self.absolute_errors.append(absolute_error)
        self.bias_window.append(residual)

        RUNNING_MAE.set(float(np.mean(self.absolute_errors)))
        RUNNING_BIAS.set(float(np.mean(self.bias_window)))
        return residual

    def observe_quality_violation(self, feature: str) -> None:
        QUALITY_VIOLATIONS.labels(feature=feature).inc()

    def _update_feature_windows(self, features: dict[str, float]) -> None:
        feature_stats = self.baseline["feature_stats"]
        for feature, value in features.items():
            self.feature_windows[feature].append(float(value))
            values = np.array(self.feature_windows[feature], dtype=float)
            live_mean = float(values.mean())
            live_std = float(values.std(ddof=0))
            baseline_mean = feature_stats[feature]["mean"]
            baseline_std = feature_stats[feature]["std"] or 1.0
            drift_score = abs(live_mean - baseline_mean) / baseline_std

            LIVE_FEATURE_MEAN.labels(feature=feature).set(live_mean)
            LIVE_FEATURE_STD.labels(feature=feature).set(live_std)
            FEATURE_DRIFT_ZSCORE.labels(feature=feature).set(drift_score)
