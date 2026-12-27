from inferix.cli import build_parser


def test_serve_defaults() -> None:
    args = build_parser().parse_args(["serve"])

    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.model_id == "Qwen/Qwen3.5-2B"
