"""Command-line interface for Inferix."""

import argparse
from collections.abc import Sequence
from typing import Optional

import uvicorn

from inferix.app import create_app
from inferix.config import ServerConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inferix", description="Serve models with Inferix.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    serve = subcommands.add_parser("serve", help="Start the Inferix HTTP server.")
    serve.add_argument("--host", default="127.0.0.1", help="Interface to bind.")
    serve.add_argument("--port", default=8000, type=int, help="Port to bind.")
    serve.add_argument("--model-id", default="Qwen/Qwen3.5-2B", help="Model identifier.")
    serve.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        help="Server logging verbosity.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        config = ServerConfig(
            host=args.host,
            port=args.port,
            model_id=args.model_id,
            log_level=args.log_level,
        )
        uvicorn.run(
            create_app(config),
            host=config.host,
            port=config.port,
            log_level=config.log_level,
        )


if __name__ == "__main__":
    main()

