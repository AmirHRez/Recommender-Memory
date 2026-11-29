"""
MemRec: the public entry point of the library.

    memrec = MemRec.from_interactions(user_items, llm, item_metadata)
    ranked = memrec.recommend(user_id, "a cozy mystery", candidate_item_ids)   # Stage-R + ranking
    memrec.record_interaction(user_id, clicked_item_id)                        # Stage-W
"""

import logging
from pathlib import Path

from recmemory.curation.curation import CurationConfig, Curator
from recmemory.data.dataset import RecDataset
from recmemory.llm.client import LLMClient
from recmemory.llm.propagate import Propagator
from recmemory.llm.rerank import RankedItem, Reranker
from recmemory.llm.synth import CollaborativeMemory, Synthesizer
from recmemory.memory.graph import UserItemGraph
from recmemory.memory.storage import MemoryStorage

logger = logging.getLogger(__name__)


class MemRec:
    def __init__(
        self,
        dataset: RecDataset,
        llm: LLMClient,
        k: int = 16,  # neighbors kept by curation
        n_facets: int = 7,  # preference facets synthesized per request
        history_items: int = 10,  # recent items used to start a new user's memory
    ):
        self.ds = dataset
        self.llm = llm
        self.history_items = history_items

        self.storage = MemoryStorage()
        self.storage.initialize_item_descriptions(dataset.item_metadata)
        self.graph = UserItemGraph(
            dataset, "test"
        )  # sees every interaction in the dataset
        self.curator = Curator(CurationConfig(k=k))
        self.synth = Synthesizer(
            llm, dataset, self.storage, self.graph, n_facets=n_facets
        )
        self.reranker = Reranker(llm, dataset, self.storage)
        self.propagator = Propagator(llm, dataset, self.storage, self.graph)
        self._facets: dict[
            int, CollaborativeMemory
        ] = {}  # last facets per user, reused by Stage-W

    @classmethod
    def from_interactions(
        cls,
        user_items: dict[int, list[int]],
        llm: LLMClient,
        item_metadata: dict[int, dict] | None = None,
        **kwargs,
    ) -> "MemRec":
        """user_items = {user_id: [item ids, oldest first]}; item_metadata = {item_id: {"title", "description"}}"""
        return cls(
            RecDataset.from_interactions(user_items, item_metadata), llm, **kwargs
        )

    # ------------------------------------------------------------------
    def recommend(
        self, user_id: int, instruction: str, candidates: list[int]
    ) -> list[RankedItem]:
        """
        Rank the candidate items for this user and request (2 LLM calls).
        Each result has the item id, a 0-1 score and a rationale grounded in the collaborative facets.
        """
        self._ensure_user_memory(user_id)
        neighbors = self.curator.curate(self.graph.get_neighbors(user_id))
        memory = self.synth.synthesize(user_id, neighbors, candidates)  # Stage-R
        self._facets[user_id] = memory
        return self.reranker.rank(user_id, instruction, memory, candidates)

    def record_interaction(self, user_id: int, item_id: int):
        """
        Call when the user interacted with an item (1 LLM call). Adds the edge to the graph and
        updates the memory of the user, the item and relevant neighbors (Stage-W).
        To keep it off the request path, call this from a background thread or a queue.
        """
        self._ensure_user_memory(user_id)
        neighbors = self.curator.curate(self.graph.get_neighbors(user_id))
        facets = self._facets.get(
            user_id, CollaborativeMemory()
        )  # from the request that led to this click
        self.propagator.propagate(user_id, item_id, facets, neighbors)
        self.graph.add_interaction(user_id, item_id)

    # ------------------------------------------------------------------
    def save(self, path: str | Path):
        """Save all memories (the interaction data stays yours to store)."""
        self.storage.save(path)

    def load(self, path: str | Path):
        self.storage.load(path)

    def _ensure_user_memory(self, user_id: int):
        """A user without a memory starts from their recent history (their memory then evolves via Stage-W)."""
        history = self.graph.get_user_items(user_id)[-self.history_items :]
        if history and self.storage.get_user_memory(user_id) is None:
            titles = "; ".join(self.ds.get_title(i) for i in history)
            self.storage.update_user_memory(
                user_id, f"Past interactions (oldest to newest): {titles}"
            )
