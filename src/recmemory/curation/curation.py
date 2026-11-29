from collections.abc import Callable
from dataclasses import dataclass

from recmemory.memory.graph import Neighbor


@dataclass
class CurationConfig:
    k: int = 16  # neighbors to keep
    min_users: int = 4  # keep at least this many user neighbors (if available)
    min_items: int = 6  # keep at least this many item neighbors (if available)
    cf_min_count: int = 3  # users sharing MORE than this many items get a boost
    cf_boost: float = 1.8
    recency_floor: float = 0.7  # recency factor: oldest -> 0.7, newest -> 1.0


def general_score(n: Neighbor, cfg: CurationConfig) -> float:
    """
    Rule 1: start from the edge weight (how strong the link is).
    Rule 2: a user who shares several items with the target is a reliable collaborative signal.
    Rule 3: recent interactions matter more (mild decay, never drops a neighbor below 70%).
    """
    score = n.edge_weight
    if n.type == "user" and n.co_interaction_count > cfg.cf_min_count:
        score *= cfg.cf_boost
    score *= cfg.recency_floor + (1 - cfg.recency_floor) * n.recency
    return score


class Curator:
    def __init__(
        self,
        config: CurationConfig | None = None,
        score_fn: Callable[[Neighbor, CurationConfig], float] = general_score,
    ):
        """score_fn can be swapped later, e.g. for LLM-generated domain rules."""
        self.cfg = config or CurationConfig()
        self.score_fn = score_fn

    def curate(self, neighbors: list[Neighbor]) -> list[Neighbor]:
        cfg = self.cfg
        scored = sorted(
            ((self.score_fn(n, cfg), n) for n in neighbors),
            key=lambda x: x[0],
            reverse=True,
        )

        # 1. Guarantee a mix: best min_users users + best min_items items
        users = [x for x in scored if x[1].type == "user"]
        items = [x for x in scored if x[1].type == "item"]
        selected = users[: cfg.min_users] + items[: cfg.min_items]
        chosen = {(n.type, n.id) for _, n in selected}

        # 2. Fill the remaining slots with the best of everything else
        for score, n in scored:
            if len(selected) >= cfg.k:
                break
            if (n.type, n.id) not in chosen:
                selected.append((score, n))
                chosen.add((n.type, n.id))

        # 3. Return best first
        selected = selected[: cfg.k]
        selected.sort(key=lambda x: x[0], reverse=True)
        return [n for _, n in selected]
