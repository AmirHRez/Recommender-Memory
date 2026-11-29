"""
Evaluate on a random subset of test users. Safe to stop and re-run: finished users are skipped.

Usage:
    uv run python scripts/evaluate.py data/processed/instructrec-books --n-users 100
    uv run python scripts/evaluate.py data/processed/instructrec-books --modes baseline memrec full --backend gemini --model <id>
"""

import argparse
import logging
from pathlib import Path

from recmemory.data.dataset import RecDataset
from recmemory.eval.evaluator import Evaluator
from recmemory.llm.client import create_client


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument(
        "--modes", nargs="+", choices=Evaluator.MODES, default=["baseline", "memrec"]
    )
    parser.add_argument("--n-users", type=int, default=100)
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="`full` mode: recent interactions replayed through Stage-W per user (1 LLM call each)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--backend", choices=["ollama", "openai", "gemini"], default="ollama"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--rpm", type=float, default=None)
    parser.add_argument(
        "--out", default=None, help="results folder (default: runs/<dataset name>)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        llm = create_client(args.backend, args.model, args.rpm)
    except ValueError as e:
        parser.error(str(e))

    ds = RecDataset.from_dir(args.data_dir)
    out = Path(args.out) if args.out else Path("runs") / Path(args.data_dir).name
    evaluator = Evaluator(ds, llm, out, warmup_items=args.warmup)
    users = evaluator.select_users(args.n_users, args.seed)

    try:
        for mode in args.modes:
            evaluator.run(mode, users)
    except Exception as e:
        print(f"\nStopped early ({str(e)[:150]}...)")
    finally:  # also report (and show usage) if the run was interrupted
        evaluator.report(args.modes, users)
        print(
            f"LLM calls this session: {llm.n_calls} | tokens in/out: {llm.input_tokens}/{llm.output_tokens}"
        )


if __name__ == "__main__":
    main()
