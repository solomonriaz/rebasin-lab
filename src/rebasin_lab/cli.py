"""CLI entrypoint for rebasin-lab."""

from __future__ import annotations

import argparse

from rebasin_lab.benchmark import run_full_benchmark
from rebasin_lab.viz import generate_all_assets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="rebasin-lab", description="Permutation alignment, REPAIR, and model merging.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_b = sub.add_parser("benchmark", help="Run full weight-space geometry & merging benchmark.")
    p_b.add_argument("--out-json", default="results/benchmark.json")
    p_b.add_argument("--seed", type=int, default=42)
    p_p = sub.add_parser("plot", help="Render dark-slate figures and barrier-flattening GIF.")
    p_p.add_argument("--report-json", default="results/benchmark.json")
    p_p.add_argument("--assets-dir", default="assets")
    args = parser.parse_args(argv)
    if args.cmd == "benchmark":
        run_full_benchmark(args.out_json, seed=args.seed)
    elif args.cmd == "plot":
        generate_all_assets(args.report_json, args.assets_dir)


if __name__ == "__main__":
    main()
