from inferix.cli import build_parser


def test_serve_defaults() -> None:
    args = build_parser().parse_args(["serve"])

    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.model_id == "Qwen/Qwen3-0.6B"
    assert args.kv_attention == "auto"


def test_generate_parses_sampling_options() -> None:
    args = build_parser().parse_args(
        ["generate", "hello", "--device", "cpu", "--temperature", "0", "--max-new-tokens", "4"]
    )

    assert args.command == "generate"
    assert args.device == "cpu"
    assert args.temperature == 0
    assert args.max_new_tokens == 4
