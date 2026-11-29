"""
Run the full pipeline (curation -> synthesis -> rerank) for ONE user with a real LLM.

Usage:
    uv run python scripts/run_one_user.py data/processed/instructrec-books                      # Ollama, qwen2.5:7b
    uv run python scripts/run_one_user.py data/processed/instructrec-books --backend openai     # needs OPENAI_API_KEY
    uv run python scripts/run_one_user.py data/processed/instructrec-books --backend gemini --model <gemini model id>
"""

import argparse
import logging
import time

from recmemory.curation.curation import Curator
from recmemory.data.dataset import RecDataset
from recmemory.llm.client import create_client
from recmemory.llm.rerank import Reranker
from recmemory.llm.synth import Synthesizer
from recmemory.memory.graph import UserItemGraph
from recmemory.memory.storage import MemoryStorage


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir")
    parser.add_argument(
        "--backend", choices=["ollama", "openai", "gemini"], default="ollama"
    )
    parser.add_argument(
        "--model", default=None, help="model name (default depends on the backend)"
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="max requests per minute (gemini defaults to 15, the free-tier limit)",
    )
    parser.add_argument(
        "--user", type=int, default=None, help="user id (default: first test user)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        llm = create_client(args.backend, args.model, args.rpm)
    except ValueError as e:
        parser.error(str(e))

    ds = RecDataset.from_dir(args.data_dir)
    storage = MemoryStorage()
    storage.initialize_item_descriptions(ds.item_metadata)
    graph = UserItemGraph(ds, "test")

    user = args.user if args.user is not None else ds.get_eval_users("test")[0]
    candidates = ds.get_candidates(user, "test")
    instruction = ds.get_instruction(user)
    target = ds.get_user_target(user, "test")
    start = time.monotonic()

    # Stage-R: curate neighbors, synthesize facets
    neighbors = Curator().curate(graph.get_neighbors(user))
    memory = Synthesizer(llm, ds, storage, graph).synthesize(
        user, neighbors, candidates
    )

    # Stage-ReRank
    ranked = Reranker(llm, ds, storage).rank(user, instruction, memory, candidates)

    print(f"\nUser {user} request: {instruction}\n")
    print(f"{len(neighbors)} neighbors -> facets:\n{memory.to_text()}\n")
    print("Ranking (* = the true next item):")
    for pos, r in enumerate(ranked, 1):
        mark = "*" if r.item_id == target else " "
        title = (storage.get_item_memory(r.item_id) or "")[:60]
        print(f" {pos:2d}{mark} {r.score:.2f}  {title}  |  {r.rationale[:100]}")
    rank = next(p for p, r in enumerate(ranked, 1) if r.item_id == target)
    print(
        f"\nTarget ranked #{rank} of {len(ranked)} | LLM calls: {llm.n_calls}, "
        f"tokens in/out: {llm.input_tokens}/{llm.output_tokens} | {time.monotonic() - start:.0f}s"
    )


if __name__ == "__main__":
    main()
