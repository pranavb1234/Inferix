"""Compare stock and constrained KV capacity with the prior real HTTP workload."""
import argparse
import importlib.util
from dataclasses import replace
from pathlib import Path

from inferix.cache.paged_cache import MetalPagePool

path = Path(__file__).resolve().parents[1] / "direct-kv-real-mps" / "run.py"
spec = importlib.util.spec_from_file_location("real_http", path)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
create_app = bench.create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("stock", "constrained"))
    parser.add_argument("round", type=int)
    args = parser.parse_args()

    def configured(config):
        app = create_app(replace(
            config, kv_attention="auto", prefill_chunk_size=128,
            mixed_prefill=True, kv_capacity_pages=30 if args.mode == "constrained" else 0,
        ))
        app_ref.append(app)
        return app

    app_ref = []
    bench.create_app = configured
    output = Path(__file__).parent / f"r{args.round}-{args.mode}.json"
    bench.run(args.mode, 4, output)
    assert isinstance(app_ref[0].state.runtime.page_pool, MetalPagePool)


if __name__ == "__main__":
    main()
