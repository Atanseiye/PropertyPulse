# House Price Model Monitoring Demo

This repo is a compact model deployment sandbox: it trains a linear regression model on synthetic real-estate data, serves predictions through a small FastAPI service, streams live requests with delayed feedback, and exposes Prometheus metrics that Grafana turns into a monitoring dashboard.

## What is in here

- `main.py`: CLI entry point for training, serving, and simulation.
- `app/training.py`: synthetic data generation and model training.
- `app/service.py`: inference API with `/predict`, `/feedback`, `/health`, and `/metrics`.
- `app/simulator.py`: live traffic generator that introduces data drift and delayed labels.
- `app/store.py`: SQLite persistence for predictions and feedback joins.
- `monitoring/prometheus.yml`: Prometheus scrape config.
- `monitoring/rules.yml`: alert rules for latency, drift, error, and feedback backlog.
- `monitoring/grafana/dashboards/house-price-monitoring.json`: provisioned Grafana dashboard.
- `docker-compose.yml`: one-command stack for API, simulator, Prometheus, and Grafana.

## Architecture

1. `python main.py train` generates a five-feature house-price dataset and trains a linear regression model.
2. `python main.py serve` loads the trained artifact and exposes prediction plus feedback endpoints.
3. `python main.py simulate` sends streaming property events to `/predict` and later posts their actual prices back to `/feedback`.
4. The service stores both sides in SQLite and updates live Prometheus metrics for:
   - request throughput
   - latency
   - prediction value distribution
   - feature drift against the training baseline
   - running MAE and bias after feedback
   - feedback backlog
5. Prometheus scrapes the service, evaluates alert rules, and Grafana visualizes the results.

## Local Python workflow

Train the model:

```bash
python main.py train
```

Start the API:

```bash
python main.py serve --host 127.0.0.1 --port 8000
```

In a second terminal, generate live traffic:

```bash
python main.py simulate --api-url http://127.0.0.1:8000 --requests 180 --interval 0.25 --drift-after 90 --feedback-delay 10
```

Useful endpoints:

- API health: `http://127.0.0.1:8000/health`
- Monitoring summary: `http://127.0.0.1:8000/monitoring/summary`
- Raw Prometheus metrics: `http://127.0.0.1:8000/metrics`

## Full monitoring stack with Docker Compose

Start Docker Desktop first, then run:

```bash
docker compose up --build
```

Services:

- API: `http://localhost:8000`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` using `admin` / `admin`

The simulator will automatically start after the API becomes healthy, send baseline traffic first, then switch into a drifted market regime so the dashboard and alerts have something real to react to.

## What to watch in Grafana

- `Prediction Throughput`: confirms the service is receiving live events.
- `Prediction Latency P95`: shows inference performance under load.
- `Feature Drift Z-Score`: spikes after the simulator switches to the shifted market regime.
- `Running MAE` and `Absolute Error P95`: rise once delayed feedback exposes concept drift.
- `Pending Feedback`: shows how much truth data is still waiting to arrive.
- `Firing Alerts`: reflects Prometheus rule state directly.

## Quick verification

```bash
python -m unittest discover -s tests -p "test_*.py"
```

I used the official Grafana Docker guidance and Prometheus getting-started docs as the reference points for the containerized monitoring setup:

- https://grafana.com/docs/grafana/latest/setup-grafana/installation/docker/
- https://prometheus.io/docs/tutorials/getting_started/
