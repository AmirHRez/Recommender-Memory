"""
Evaluation runner. Saves every finished user to disk, so a run that is stopped
(quota, Ctrl-C, crash) can simply be started again and continues where it left off.

Modes:
  baseline  ranking from the request + the user's recent history (1 LLM call per user)
  memrec    + collaborative facets from neighbors (Stage-R)                  (2 calls)
  full      + Stage-W warm-up: replay the user's last few interactions so the user,
            item and neighbor memories evolve before ranking              (2 + warmup calls)

Each mode has its own memory, so memory updates made in `full` never leak into the other modes.

Output folder:
  ranked_<mode>.jsonl   one line per user: target, rank, scores and rationales
  facets.jsonl          Stage-R results of `memrec` (facets_full.jsonl for `full`)
  updates_full.jsonl    every memory update and replayed interaction of `full`
"""

import json
import logging
import random
from dataclasses import asdict
from pathlib import Path

from recmemory.curation.curation import Curator
from recmemory.data.dataset import RecDataset
from recmemory.eval.metrics import compute_metrics, paired_comparison
from recmemory.llm.client import LLMClient
from recmemory.llm.propagate import Propagator
from recmemory.llm.rerank import Reranker
from recmemory.llm.synth import CollaborativeMemory, Facet, Synthesizer
from recmemory.memory.graph import UserItemGraph
from recmemory.memory.storage import MemoryStorage

logger = logging.getLogger(__name__)


class JsonlStore:
    """{user_id: record} kept in memory and appended to a JSONL file as records arrive."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: dict[int, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self.records[rec["user_id"]] = rec
                except (json.JSONDecodeError, KeyError):
                    continue  # half-written last line after a crash

    def __contains__(self, user_id: int) -> bool:
        return user_id in self.records

    def get(self, user_id: int) -> dict | None:
        return self.records.get(user_id)

    def put(self, record: dict):
        self.records[record["user_id"]] = record
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class _Pipeline:
    """Memory + LLM components for one mode."""

    def __init__(self, ev: "Evaluator", mode: str):
        self.storage = MemoryStorage()
        self.storage.initialize_item_descriptions(ev.ds.item_metadata)
        self.synth = Synthesizer(ev.llm, ev.ds, self.storage, ev.graph)
        self.reranker = Reranker(ev.llm, ev.ds, self.storage)

        facets_file = "facets.jsonl" if mode == "memrec" else f"facets_{mode}.jsonl"
        self.facet_store = JsonlStore(ev.out_dir / facets_file)

        self.propagator = None
        self.replayed: set[tuple[int, int]] = (
            set()
        )  # (user, item) interactions already replayed
        if mode == "full":
            self.log_path = ev.out_dir / "updates_full.jsonl"
            self._restore_from_log()
            self.propagator = Propagator(
                ev.llm,
                ev.ds,
                self.storage,
                ev.graph,
                on_update=lambda kind, node_id, text: self._log(
                    {"type": kind, "id": node_id, "memory": text}
                ),
            )

    def mark_replayed(self, user: int, item: int):
        self.replayed.add((user, item))
        self._log({"type": "replayed", "user": user, "item": item})

    def _log(self, record: dict):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _restore_from_log(self):
        """Re-apply the memory updates of earlier sessions, in order."""
        if not self.log_path.exists():
            return
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # half-written last line after a crash
            if rec["type"] == "user":
                self.storage.update_user_memory(rec["id"], rec["memory"])
            elif rec["type"] == "item":
                self.storage.update_item_memory(rec["id"], rec["memory"])
            elif rec["type"] == "replayed":
                self.replayed.add((rec["user"], rec["item"]))


class Evaluator:
    MODES = ("baseline", "memrec", "full")

    def __init__(
        self,
        dataset: RecDataset,
        llm: LLMClient,
        out_dir: str | Path,
        curator: Curator | None = None,
        history_items: int = 10,  # how many past items go into the user's starting memory
        warmup_items: int = 3,  # `full` mode: how many recent interactions to replay through Stage-W
    ):
        self.ds = dataset
        self.llm = llm
        self.out_dir = Path(out_dir)
        self.curator = curator or Curator()
        self.history_items = history_items
        self.warmup_items = warmup_items

        self.graph = UserItemGraph(dataset, "test")
        self.stores = {
            m: JsonlStore(self.out_dir / f"ranked_{m}.jsonl") for m in self.MODES
        }
        self._pipelines: dict[str, _Pipeline] = {}

    def pipeline(self, mode: str) -> _Pipeline:
        if mode not in self._pipelines:
            self._pipelines[mode] = _Pipeline(self, mode)
        return self._pipelines[mode]

    # ------------------------------------------------------------------
    def select_users(self, n_users: int | None = None, seed: int = 0) -> list[int]:
        """Random subset of the test users (same seed -> same users, so runs can be resumed)."""
        users = sorted(self.ds.get_eval_users("test"))
        if n_users is None or n_users >= len(users):
            return users
        return sorted(random.Random(seed).sample(users, n_users))

    def run(self, mode: str, users: list[int]) -> int:
        """Evaluate users not done yet. Returns the number of users that failed (and will be retried)."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        store = self.stores[mode]
        todo = [u for u in users if u not in store]
        logger.info(
            "%s: %d users done already, %d to go",
            mode,
            len(users) - len(todo),
            len(todo),
        )

        n_failed = 0
        for i, user in enumerate(todo, 1):
            record = self._evaluate_user(user, mode)
            if record is None:
                n_failed += 1
                continue
            store.put(record)
            if i % 10 == 0:
                logger.info("%s: %d/%d", mode, i, len(todo))
        if n_failed:
            logger.warning(
                "%s: %d users failed (LLM returned no valid JSON); run again to retry them",
                mode,
                n_failed,
            )
        return n_failed

    # ------------------------------------------------------------------
    def _evaluate_user(self, user: int, mode: str) -> dict | None:
        pipe = self.pipeline(mode)
        self._seed_user_memory(user, pipe)
        if mode == "full":
            self._warm_up(user, pipe)

        candidates = self.ds.get_candidates(user, "test")
        target = self.ds.get_user_target(user, "test")
        if mode == "baseline":
            memory = CollaborativeMemory()  # no collaborative signals
        else:
            memory = self._collaborative_memory(user, candidates, pipe)
        ranked = pipe.reranker.rank(
            user, self.ds.get_instruction(user), memory, candidates
        )

        if all(r.score == 0 and not r.rationale for r in ranked):
            return None  # the ranking call failed
        rank = next(
            (p for p, r in enumerate(ranked, 1) if r.item_id == target), len(ranked) + 1
        )
        return {
            "user_id": user,
            "target": target,
            "rank": rank,
            "ranked": [asdict(r) for r in ranked],
        }

    def _collaborative_memory(
        self, user: int, candidates: list[int], pipe: _Pipeline
    ) -> CollaborativeMemory:
        cached = pipe.facet_store.get(user)
        if cached is not None:
            return CollaborativeMemory([Facet(**f) for f in cached["facets"]])
        neighbors = self.curator.curate(self.graph.get_neighbors(user))
        memory = pipe.synth.synthesize(user, neighbors, candidates)
        if memory.facets:  # don't cache failures: they get retried next time
            pipe.facet_store.put(
                {"user_id": user, "facets": [asdict(f) for f in memory.facets]}
            )
        return memory

    def _warm_up(self, user: int, pipe: _Pipeline):
        """
        Stage-W: replay the user's last few interactions (all before the test target), one LLM call
        each, so their memory, the items and the neighbors evolve. Replays already done are skipped.
        """
        recent = self.ds.get_user_history(user, "test")[-self.warmup_items :]
        pending = [item for item in recent if (user, item) not in pipe.replayed]
        if not pending:
            return
        neighbors = self.curator.curate(self.graph.get_neighbors(user))
        for item in pending:
            if (
                pipe.propagator.propagate(user, item, CollaborativeMemory(), neighbors)
                is not None
            ):
                pipe.mark_replayed(user, item)

    def _seed_user_memory(self, user: int, pipe: _Pipeline):
        """
        Users start with no memory, so we start each user's memory from their recent history
        (only items BEFORE the test target). Stage-W then rewrites it in `full` mode.
        """
        if pipe.storage.get_user_memory(user) is None:
            history = self.ds.get_user_history(user, "test")[-self.history_items :]
            titles = "; ".join(self.ds.get_title(i) for i in history)
            pipe.storage.update_user_memory(
                user, f"Past interactions (oldest to newest): {titles}"
            )

    # ------------------------------------------------------------------
    def report(self, modes: list[str], users: list[int] | None = None) -> dict:
        """Metrics for each mode on the users that ALL the modes have finished (a fair comparison)."""
        ranks = {
            m: {
                u: r["rank"]
                for u, r in self.stores[m].records.items()
                if users is None or u in users
            }
            for m in modes
        }
        common = (
            sorted(set.intersection(*(set(r) for r in ranks.values()))) if ranks else []
        )
        if not common:
            print("No finished users to report.")
            return {}

        n_candidates = len(self.ds.get_candidates(common[0], "test"))
        results = {m: compute_metrics([ranks[m][u] for u in common]) for m in modes}
        results["random"] = compute_metrics(
            list(range(1, n_candidates + 1))
        )  # expected score of random order

        print(f"\nUsers evaluated: {len(common)} | candidates per user: {n_candidates}")
        for name, metrics in results.items():
            print(
                f"  {name:9s} " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items())
            )

        report = {"n_users": len(common), **results, "paired": {}}
        for a, b in zip(modes, modes[1:]):  # each mode against the one before it
            cmp = paired_comparison(
                [ranks[a][u] for u in common], [ranks[b][u] for u in common]
            )
            lo, hi = cmp["h1_diff_ci"]
            print(
                f"\n  {b} vs {a}: better on {cmp['wins']} users, worse on {cmp['losses']}, "
                f"same on {cmp['ties']} (sign test p={cmp['p_value']:.3f})"
            )
            print(
                f"  H@1 difference: {cmp['h1_diff']:+.3f} (95% CI {lo:+.3f} to {hi:+.3f})"
            )
            report["paired"][f"{b} vs {a}"] = cmp
        return report
