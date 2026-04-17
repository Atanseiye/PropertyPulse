from __future__ import annotations

from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np

from app.config import FEATURE_BOUNDS, FEATURE_NAMES


@dataclass(frozen=True, slots=True)
class MarketRegime:
    name: str
    intercept: float
    square_feet_weight: float
    bedrooms_weight: float
    bathrooms_weight: float
    age_penalty: float
    distance_penalty: float
    square_feet_shift: float = 0.0
    bedroom_shift: float = 0.0
    bathroom_shift: float = 0.0
    age_shift: float = 0.0
    distance_shift: float = 0.0
    noise_std: float = 22000.0


@dataclass(slots=True)
class StreamEvent:
    features: dict[str, float]
    actual_price: float
    regime: str


BASELINE_REGIME = MarketRegime(
    name="baseline",
    intercept=65000.0,
    square_feet_weight=185.0,
    bedrooms_weight=18000.0,
    bathrooms_weight=24000.0,
    age_penalty=1450.0,
    distance_penalty=3200.0,
)

SHIFTED_REGIME = MarketRegime(
    name="market_shift",
    intercept=105000.0,
    square_feet_weight=210.0,
    bedrooms_weight=16000.0,
    bathrooms_weight=26000.0,
    age_penalty=1100.0,
    distance_penalty=2300.0,
    square_feet_shift=260.0,
    bedroom_shift=0.2,
    bathroom_shift=0.2,
    age_shift=6.0,
    distance_shift=7.0,
    noise_std=30000.0,
)


def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _round_to_half(value: float) -> float:
    return round(value * 2.0) / 2.0


def sample_features(
    rng: np.random.Generator,
    regime: MarketRegime,
) -> dict[str, float]:
    square_feet = round(
        _clip(
            float(rng.normal(1750.0 + regime.square_feet_shift, 325.0)),
            *FEATURE_BOUNDS["square_feet"],
        ),
        2,
    )
    bedrooms = int(
        round(
            _clip(
                float(rng.normal(3.2 + regime.bedroom_shift, 0.9)),
                *FEATURE_BOUNDS["bedrooms"],
            )
        )
    )
    bathrooms = _round_to_half(
        _clip(
            float(rng.normal(2.2 + regime.bathroom_shift, 0.7)),
            *FEATURE_BOUNDS["bathrooms"],
        )
    )
    age_years = round(
        _clip(
            float(rng.normal(18.0 + regime.age_shift, 13.0)),
            *FEATURE_BOUNDS["age_years"],
        ),
        2,
    )
    distance_to_city_km = round(
        _clip(
            float(rng.normal(13.5 + regime.distance_shift, 5.5)),
            *FEATURE_BOUNDS["distance_to_city_km"],
        ),
        2,
    )
    return {
        "square_feet": square_feet,
        "bedrooms": float(bedrooms),
        "bathrooms": float(bathrooms),
        "age_years": age_years,
        "distance_to_city_km": distance_to_city_km,
    }


def calculate_price(
    features: dict[str, float],
    rng: np.random.Generator,
    regime: MarketRegime,
) -> float:
    price = (
        regime.intercept
        + regime.square_feet_weight * features["square_feet"]
        + regime.bedrooms_weight * features["bedrooms"]
        + regime.bathrooms_weight * features["bathrooms"]
        - regime.age_penalty * features["age_years"]
        - regime.distance_penalty * features["distance_to_city_km"]
        + float(rng.normal(0.0, regime.noise_std))
    )
    return round(max(price, 55000.0), 2)


def generate_dataset(
    sample_count: int,
    seed: int,
    regime: MarketRegime = BASELINE_REGIME,
) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, float]] = []
    for _ in range(sample_count):
        features = sample_features(rng, regime)
        price = calculate_price(features, rng, regime)
        record = {**features, "price": price, "regime": regime.name}
        records.append(record)
    return records


def generate_stream_event(
    rng: np.random.Generator,
    regime: MarketRegime,
) -> StreamEvent:
    features = sample_features(rng, regime)
    actual_price = calculate_price(features, rng, regime)
    return StreamEvent(features=features, actual_price=actual_price, regime=regime.name)


def records_to_training_arrays(
    records: list[dict[str, float]],
) -> tuple[np.ndarray, np.ndarray]:
    feature_matrix = np.array(
        [[record[feature] for feature in FEATURE_NAMES] for record in records],
        dtype=float,
    )
    targets = np.array([record["price"] for record in records], dtype=float)
    return feature_matrix, targets


def write_dataset_csv(path: Path, records: list[dict[str, float]]) -> None:
    fieldnames = [*FEATURE_NAMES, "price", "regime"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
