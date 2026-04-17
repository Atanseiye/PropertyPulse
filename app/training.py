from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json

from joblib import dump
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from app.config import FEATURE_NAMES, ensure_runtime_directories, load_settings
from app.data import BASELINE_REGIME, generate_dataset, records_to_training_arrays, write_dataset_csv


@dataclass(slots=True)
class TrainingResult:
    sample_count: int
    train_rows: int
    test_rows: int
    mae: float
    rmse: float
    r2: float
    intercept: float
    coefficients: dict[str, float]
    model_path: str
    baseline_path: str
    training_data_path: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def train_and_serialize(
    sample_count: int = 2500,
    test_size: float = 0.25,
    seed: int = 7,
) -> TrainingResult:
    settings = load_settings()
    ensure_runtime_directories(settings)

    records = generate_dataset(
        sample_count=sample_count,
        seed=seed,
        regime=BASELINE_REGIME,
    )
    feature_matrix, targets = records_to_training_arrays(records)
    train_features, test_features, train_targets, test_targets = train_test_split(
        feature_matrix,
        targets,
        test_size=test_size,
        random_state=seed,
    )

    model = LinearRegression()
    model.fit(train_features, train_targets)
    predictions = model.predict(test_features)

    mae = round(float(mean_absolute_error(test_targets, predictions)), 2)
    rmse = round(
        float(np.sqrt(mean_squared_error(test_targets, predictions))),
        2,
    )
    r2 = round(float(r2_score(test_targets, predictions)), 4)
    trained_at = datetime.now(timezone.utc).isoformat()
    coefficients = {
        feature: round(float(weight), 4)
        for feature, weight in zip(FEATURE_NAMES, model.coef_, strict=True)
    }

    baseline = {
        "trained_at": trained_at,
        "feature_names": FEATURE_NAMES,
        "feature_stats": {
            feature: {
                "mean": round(float(train_features[:, index].mean()), 4),
                "std": round(float(train_features[:, index].std(ddof=0)), 4),
            }
            for index, feature in enumerate(FEATURE_NAMES)
        },
        "training_metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
        },
        "model_coefficients": coefficients,
        "model_intercept": round(float(model.intercept_), 4),
    }

    dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
        },
        settings.model_path,
    )
    settings.baseline_path.write_text(
        json.dumps(baseline, indent=2),
        encoding="utf-8",
    )
    write_dataset_csv(settings.training_data_path, records)

    return TrainingResult(
        sample_count=sample_count,
        train_rows=int(train_features.shape[0]),
        test_rows=int(test_features.shape[0]),
        mae=mae,
        rmse=rmse,
        r2=r2,
        intercept=round(float(model.intercept_), 4),
        coefficients=coefficients,
        model_path=str(settings.model_path),
        baseline_path=str(settings.baseline_path),
        training_data_path=str(settings.training_data_path),
    )
