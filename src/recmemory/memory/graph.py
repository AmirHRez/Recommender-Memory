"""
User-item graph: finds the raw neighbors N(u) of a user, with the edge features
that the curation rules (next stage) use to pick the top-k.
"""
# TODO: Add co-engagement

import math
from collections import defaultdict
from dataclasses import dataclass

# Placeholder for features we don't compute yet. MemRec's own experiments also used
# constant similarity scores (no embeddings) to keep this step fast.
DEFAULT_SIMILARITY = 0.5


@dataclass
class Neighbor:
    type: str  # "user" or "item"
    id: int
    co_interaction_count: (
        int  # user: shared items with target | item: other users who interacted with it
    )
    recency: (
        float  # 0-1, higher = more recent (based on position in the target's history)
    )
    edge_weight: float  # user: cosine overlap (0-1) | item: same as recency
    metadata_overlap: float = DEFAULT_SIMILARITY
    memory_similarity: float = DEFAULT_SIMILARITY


class UserItemGraph:
    """Bipartite user-item graph built from the interactions visible at `split` time."""

    def __init__(self, dataset, split: str = "test"):
        """
        split='valid' -> train items only; split='test' -> train + valid items.
        The prediction target is never part of the graph (no leakage).
        """
        # dict.fromkeys removes duplicate items but keeps the time order
        self.items_by_user = {
            u: list(dict.fromkeys(dataset.get_user_history(u, split)))
            for u in dataset.train_data
        }
        self.users_by_item = defaultdict(list)
        for user_id, items in self.items_by_user.items():
            for item_id in items:
                self.users_by_item[item_id].append(user_id)

    def add_interaction(self, user_id: int, item_id: int):
        """Add a new user-item edge (for live use, after the graph was built)."""
        items = self.items_by_user.setdefault(user_id, [])
        if item_id not in items:
            items.append(item_id)
            self.users_by_item[item_id].append(user_id)

    def get_user_items(self, user_id: int) -> list[int]:
        return self.items_by_user.get(user_id, [])

    def get_item_users(self, item_id: int) -> list[int]:
        return self.users_by_item.get(item_id, [])

    def get_neighbors(
        self, user_id: int, max_items: int = 30, max_users: int = 30
    ) -> list[Neighbor]:
        """
        Raw neighbor pool of a user (curation will prune it to top-k later):
          - item neighbors: the user's own history items, most recent first
          - user neighbors: peers sharing items with the user, most shared first
        """
        items = self.get_user_items(user_id)
        n = len(items)
        recency = {
            item: (pos + 1) / n for pos, item in enumerate(items)
        }  # last item = 1.0

        # Item neighbors
        item_neighbors = [
            Neighbor(
                "item",
                item,
                len(self.get_item_users(item)) - 1,
                recency[item],
                recency[item],
            )
            for item in items
        ]
        item_neighbors.sort(key=lambda x: x.recency, reverse=True)

        # User neighbors: count shared items, remember the most recent shared one
        overlap = defaultdict(int)
        last_shared = defaultdict(float)
        for item in items:
            for peer in self.get_item_users(item):
                if peer != user_id:
                    overlap[peer] += 1
                    last_shared[peer] = max(last_shared[peer], recency[item])

        user_neighbors = []
        for peer, count in sorted(overlap.items(), key=lambda x: x[1], reverse=True)[
            :max_users
        ]:
            cosine = count / math.sqrt(n * len(self.get_user_items(peer)))
            user_neighbors.append(
                Neighbor("user", peer, count, last_shared[peer], cosine)
            )

        return item_neighbors[:max_items] + user_neighbors

    def get_stats(self) -> dict:
        n_edges = sum(len(items) for items in self.items_by_user.values())
        return {
            "n_users": len(self.items_by_user),
            "n_items": len(self.users_by_item),
            "n_edges": n_edges,
            "avg_user_degree": n_edges / max(len(self.items_by_user), 1),
            "avg_item_degree": n_edges / max(len(self.users_by_item), 1),
        }

    def __repr__(self):
        s = self.get_stats()
        return f"UserItemGraph(users={s['n_users']}, items={s['n_items']}, edges={s['n_edges']})"
