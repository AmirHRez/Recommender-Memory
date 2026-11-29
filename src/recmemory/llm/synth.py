"""
Stage-R synthesis: turn the curated neighbors into a few preference "facets"
(the collaborative memory M_collab) that the ranking LLM will read.
"""

import logging
from dataclasses import dataclass, field

from recmemory.data.dataset import RecDataset
from recmemory.llm.client import LLMClient, get_list
from recmemory.memory.graph import Neighbor, UserItemGraph
from recmemory.memory.storage import MemoryStorage, clean_text

logger = logging.getLogger(__name__)

# Based on the paper's Stage-R prompt (Appendix F.3, Figure 18)
SYNTHESIS_PROMPT = """You are an intelligent memory retrieval system for personalized recommendation. \
Your task is to analyze the user's personal memory and the collaborative memories from their neighbors \
to extract preference facets.

Target User: User-{user_id}
User's Personal Memory: {user_memory}

Collaborative Neighbors (other users and items related to this user):
{neighbors}

Context (candidate items, for context only, do not score them):
{candidates}

Your Task: Identify {n_facets} distinct preference facets that characterize this user's interests and tastes. \
For each facet provide:
1. "facet": a concise natural language description of the preference (e.g. "interest in mystery novels with strong female protagonists")
2. "confidence": a number between 0 and 1 for how strongly the evidence supports this facet
3. "supporting_neighbors": the IDs of the neighbors that provide evidence (e.g. ["User-123", "Item-456"]); use only IDs from the list above

Respond with a JSON object of the form:
{{"facets": [{{"facet": "...", "confidence": 0.8, "supporting_neighbors": ["User-123"]}}]}}
"""


@dataclass
class Facet:
    facet: str
    confidence: float
    supporting_neighbors: list[str] = field(default_factory=list)


@dataclass
class CollaborativeMemory:
    """M_collab: the set of facets handed to the ranking LLM."""

    facets: list[Facet] = field(default_factory=list)

    def to_text(self) -> str:
        """Text for the ranking prompt."""
        if not self.facets:
            return "No collaborative signals available."
        lines = []
        for f in self.facets:
            evidence = (
                f" (evidence: {', '.join(f.supporting_neighbors)})"
                if f.supporting_neighbors
                else ""
            )
            lines.append(f"- {f.facet} [confidence {f.confidence:.2f}]{evidence}")
        return "\n".join(lines)


class Synthesizer:
    def __init__(
        self,
        llm: LLMClient,
        dataset: RecDataset,
        storage: MemoryStorage,
        graph: UserItemGraph,
        n_facets: int = 7,  # paper: Nf = 7
        neighbor_chars: int = 200,  # max characters of an item neighbor's memory
        recent_items: int = 3,  # items shown for a user neighbor
    ):
        self.llm = llm
        self.dataset = dataset
        self.storage = storage
        self.graph = graph
        self.n_facets = n_facets
        self.neighbor_chars = neighbor_chars
        self.recent_items = recent_items

    # ------------------------------------------------------------------
    def synthesize(
        self,
        user_id: int,
        neighbors: list[Neighbor],
        candidates: list[int] | None = None,
    ) -> CollaborativeMemory:
        """Neighbors should already be curated (top-k). Returns empty memory if nothing usable."""
        if not neighbors:
            return CollaborativeMemory()

        prompt = self.build_prompt(user_id, neighbors, candidates or [])
        try:
            data = self.llm.complete_json(prompt)
        except ValueError:
            logger.warning(
                "Synthesis failed for user %d: falling back to no collaborative memory",
                user_id,
            )
            return CollaborativeMemory()

        valid_ids = {self._neighbor_id(n) for n in neighbors}
        return CollaborativeMemory(self._parse_facets(data, valid_ids))

    # ------------------------------------------------------------------
    def build_prompt(
        self, user_id: int, neighbors: list[Neighbor], candidates: list[int]
    ) -> str:
        return SYNTHESIS_PROMPT.format(
            user_id=user_id,
            user_memory=self.storage.render_user_summary(user_id),
            neighbors="\n".join(self._describe_neighbor(n) for n in neighbors),
            candidates="\n".join(f"- {self.item_title(i)}" for i in candidates)
            or "(none)",
            n_facets=self.n_facets,
        )

    def _describe_neighbor(self, n: Neighbor) -> str:
        """Tiered representation (paper A.3): short item memory for items, recent titles for users."""
        if n.type == "item":
            text = self.storage.get_item_memory(n.id) or self.item_title(n.id)
            text = text[: self.neighbor_chars]
        else:
            recent = self.graph.get_user_items(n.id)[-self.recent_items :]
            text = "recently interacted with: " + "; ".join(
                self.item_title(i) for i in recent
            )
        return f"- {self._neighbor_id(n)}: {text}"

    def _parse_facets(self, data, valid_ids: set[str]) -> list[Facet]:
        facets = []
        for raw in get_list(data, "facets"):
            if not isinstance(raw, dict) or not str(raw.get("facet", "")).strip():
                continue
            try:
                confidence = min(max(float(raw.get("confidence", 0.5)), 0.0), 1.0)
            except (TypeError, ValueError):
                confidence = 0.5
            support = raw.get("supporting_neighbors", [])
            support = (
                [s for s in support if s in valid_ids]
                if isinstance(support, list)
                else []
            )
            facets.append(Facet(str(raw["facet"]).strip(), confidence, support))
        facets.sort(key=lambda f: f.confidence, reverse=True)
        return facets[: self.n_facets]

    # ------------------------------------------------------------------
    @staticmethod
    def _neighbor_id(n: Neighbor) -> str:
        return f"{'User' if n.type == 'user' else 'Item'}-{n.id}"

    def item_title(self, item_id: int) -> str:
        meta = self.dataset.item_metadata.get(item_id, {})
        return clean_text(meta.get("title")) or f"Item-{item_id}"
