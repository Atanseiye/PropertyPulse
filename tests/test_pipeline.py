from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
import logging
import warnings

warnings.filterwarnings(
    "ignore",
    message="Pandas requires version.*numexpr.*",
)
warnings.filterwarnings(
    "ignore",
    message="The 'app' shortcut is now deprecated.*",
    category=DeprecationWarning,
)

from fastapi.testclient import TestClient

from app.service import create_app
from app.training import train_and_serialize


class PipelineTestCase(unittest.TestCase):
    def test_training_prediction_and_feedback_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            overrides = {
                "ARTIFACT_DIR": str(tmp_path / "artifacts"),
                "STATE_DIR": str(tmp_path / "state"),
                "LOG_DIR": str(tmp_path / "logs"),
                "MODEL_PATH": str(tmp_path / "artifacts" / "house_price_model.joblib"),
                "BASELINE_PATH": str(tmp_path / "artifacts" / "training_baseline.json"),
                "TRAINING_DATA_PATH": str(tmp_path / "artifacts" / "training_data.csv"),
                "DB_PATH": str(tmp_path / "state" / "prediction_store.sqlite"),
                "SERVICE_LOG_PATH": str(tmp_path / "logs" / "service.log"),
                "SIMULATOR_LOG_PATH": str(tmp_path / "logs" / "simulator.log"),
            }
            previous = {key: os.environ.get(key) for key in overrides}
            os.environ.update(overrides)

            try:
                result = train_and_serialize(sample_count=512, seed=11)
                self.assertGreater(result.r2, 0.75)

                with TestClient(create_app()) as client:
                    prediction_response = client.post(
                        "/predict",
                        json={
                            "square_feet": 1850,
                            "bedrooms": 3,
                            "bathrooms": 2.5,
                            "age_years": 12,
                            "distance_to_city_km": 8,
                            "source": "test-suite",
                            "regime": "baseline",
                        },
                    )
                    self.assertEqual(prediction_response.status_code, 200)
                    prediction_body = prediction_response.json()
                    self.assertIn("request_id", prediction_body)
                    self.assertGreater(prediction_body["predicted_price"], 0)

                    feedback_response = client.post(
                        "/feedback",
                        json={
                            "request_id": prediction_body["request_id"],
                            "actual_price": 430000,
                        },
                    )
                    self.assertEqual(feedback_response.status_code, 200)
                    feedback_body = feedback_response.json()
                    self.assertIn("absolute_error", feedback_body)

                    health_response = client.get("/health")
                    self.assertEqual(health_response.status_code, 200)
                    health_body = health_response.json()
                    self.assertEqual(health_body["status"], "ok")
                    self.assertEqual(health_body["store"]["pending_feedback"], 0)

                    metrics_response = client.get("/metrics")
                    self.assertEqual(metrics_response.status_code, 200)
                    self.assertIn(
                        "house_price_running_mae_dollars",
                        metrics_response.text,
                    )
            finally:
                logging.shutdown()
                for logger_name in ("house-price-api", "house-price-simulator"):
                    logger = logging.getLogger(logger_name)
                    for handler in list(logger.handlers):
                        handler.close()
                        logger.removeHandler(handler)
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


if __name__ == "__main__":
    unittest.main()
