from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = ROOT_DIR / "artifacts"
STATE_DIR = ROOT_DIR / "state"
LOG_DIR = ROOT_DIR / "logs"

FEATURE_NAMES = [
    "square_feet",
    "bedrooms",
    "bathrooms",
    "age_years",
    "distance_to_city_km",
]

FEATURE_BOUNDS = {
    "square_feet": (500.0, 4500.0),
    "bedrooms": (1.0, 7.0),
    "bathrooms": (1.0, 5.0),
    "age_years": (0.0, 100.0),
    "distance_to_city_km": (0.5, 50.0),
}


@dataclass(slots=True)
class Settings:
    root_dir: Path
    artifact_dir: Path
    state_dir: Path
    log_dir: Path
    model_path: Path
    baseline_path: Path
    training_data_path: Path
    db_path: Path
    service_log_path: Path
    simulator_log_path: Path
    live_window_size: int
    service_name: str


def _path_from_env(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default)))


def load_settings() -> Settings:
    return Settings(
        root_dir=ROOT_DIR,
        artifact_dir=_path_from_env("ARTIFACT_DIR", ARTIFACT_DIR),
        state_dir=_path_from_env("STATE_DIR", STATE_DIR),
        log_dir=_path_from_env("LOG_DIR", LOG_DIR),
        model_path=_path_from_env("MODEL_PATH", ARTIFACT_DIR / "house_price_model.joblib"),
        baseline_path=_path_from_env(
            "BASELINE_PATH",
            ARTIFACT_DIR / "training_baseline.json",
        ),
        training_data_path=_path_from_env(
            "TRAINING_DATA_PATH",
            ARTIFACT_DIR / "training_data.csv",
        ),
        db_path=_path_from_env("DB_PATH", STATE_DIR / "prediction_store.sqlite"),
        service_log_path=_path_from_env("SERVICE_LOG_PATH", LOG_DIR / "service.log"),
        simulator_log_path=_path_from_env(
            "SIMULATOR_LOG_PATH",
            LOG_DIR / "simulator.log",
        ),
        live_window_size=int(os.getenv("LIVE_WINDOW_SIZE", "200")),
        service_name=os.getenv("SERVICE_NAME", "house-price-api"),
    )


def ensure_runtime_directories(settings: Settings) -> None:
    directories = {
        settings.artifact_dir,
        settings.state_dir,
        settings.log_dir,
        settings.model_path.parent,
        settings.baseline_path.parent,
        settings.training_data_path.parent,
        settings.db_path.parent,
        settings.service_log_path.parent,
        settings.simulator_log_path.parent,
    }
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
