from __future__ import annotations

import argparse
from dataclasses import asdict
import json

import uvicorn

from app.simulator import run_simulation
from app.training import train_and_serialize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="House price model monitoring demo.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Generate data and train the model.")
    train_parser.add_argument("--sample-count", type=int, default=2500)
    train_parser.add_argument("--test-size", type=float, default=0.25)
    train_parser.add_argument("--seed", type=int, default=7)

    serve_parser = subparsers.add_parser("serve", help="Run the inference API.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")

    simulate_parser = subparsers.add_parser(
        "simulate",
        help="Send synthetic live traffic and delayed feedback to the API.",
    )
    simulate_parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
    )
    simulate_parser.add_argument("--requests", type=int, default=240)
    simulate_parser.add_argument("--interval", type=float, default=0.5)
    simulate_parser.add_argument("--drift-after", type=int, default=120)
    simulate_parser.add_argument("--feedback-delay", type=int, default=8)
    simulate_parser.add_argument("--seed", type=int, default=7)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        result = train_and_serialize(
            sample_count=args.sample_count,
            test_size=args.test_size,
            seed=args.seed,
        )
        print(json.dumps(result.as_dict(), indent=2))
        return

    if args.command == "serve":
        uvicorn.run(
            "app.service:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return

    if args.command == "simulate":
        result = run_simulation(
            api_url=args.api_url,
            request_count=args.requests,
            interval_seconds=args.interval,
            drift_after=args.drift_after,
            feedback_delay=args.feedback_delay,
            seed=args.seed,
        )
        print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()
