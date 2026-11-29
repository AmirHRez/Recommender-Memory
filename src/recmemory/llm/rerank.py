"""
Stage-ReRank (grounded reasoning): the ranking LLM scores every candidate item using the
user's request, their own memory and the collaborative facets from Stage-R.
"""

import json
import logging
import re
from dataclasses import dataclass

from recmemory.data.dataset import RecDataset
from recmemory.llm.client import LLMClient, get_list
from recmemory.llm.synth import CollaborativeMemory
from recmemory.memory.storage import MemoryStorage, clean_text

logger = logging.getLogger(__name__)

# Based on the paper's Stage-ReRank prompt (Appendix F.4, Figure 19)
RERANK_PROMPT = """You are an intelligent recommendation scoring system. Your task is to evaluate how well \
each candidate item matches the target user's preferences, based on their request, their personal memory \
and collaborative signals.

Target User: User-{user_id}
User's Current Request: {instruction}
User's Personal Memory: {user_memory}

User Preferences (extracted from collaborative memories):
{facets}

Candidate Items:
{candidates}

Your Task: For each candidate item above, give a relevance score between 0 and 1:
- 1.0 = excellent match, highly aligned with the request and the user's preferences
- 0.5 = moderate match, partially relevant
- 0.0 = poor match, not aligned with the user's interests
For each item also give a brief rationale explaining the score, based on the request, the preference \
facets and the personal memory.

Respond with a JSON object of the form:
{{"scores": [{{"item_id": 123, "score": 0.8, "rationale": "..."}}]}}
Include every candidate exactly once, using the item_id shown above.
"""


@dataclass
class RankedItem:
    item_id: int
    score: float
    rationale: str = ""


class Reranker:
    def __init__(
        self,
        llm: LLMClient,
        dataset: RecDataset,
        storage: MemoryStorage,
        item_chars: int = 300,  # max characters of each candidate's memory in the prompt
    ):
        self.llm = llm
        self.dataset = dataset
        self.storage = storage
        self.item_chars = item_chars

    def rank(
        self,
        user_id: int,
        instruction: str,
        memory: CollaborativeMemory,
        candidates: list[int],
    ) -> list[RankedItem]:
        """Returns all candidates, best first. Ties keep the original candidate order."""
        if not candidates:
            return []

        prompt = self.build_prompt(user_id, instruction, memory, candidates)
        try:
            data = self.llm.complete_json(prompt)
        except ValueError:
            logger.warning(
                "Ranking failed for user %d: returning candidates unscored", user_id
            )
            return [RankedItem(i, 0.0) for i in candidates]
        return self._parse_scores(data, candidates, user_id)

    # ------------------------------------------------------------------
    def build_prompt(
        self,
        user_id: int,
        instruction: str,
        memory: CollaborativeMemory,
        candidates: list[int],
    ) -> str:
        return RERANK_PROMPT.format(
            user_id=user_id,
            instruction=instruction.strip() or "(no specific request)",
            user_memory=self.storage.render_user_summary(user_id),
            facets=memory.to_text(),
            candidates="\n".join(
                f"- item_id {i}: {self._describe(i)}" for i in candidates
            ),
        )

    def _describe(self, item_id: int) -> str:
        text = self.storage.get_item_memory(item_id)
        if not text:
            text = (
                clean_text(self.dataset.item_metadata.get(item_id, {}).get("title"))
                or f"Item-{item_id}"
            )
        return text[: self.item_chars]

    def _parse_scores(
        self, data, candidates: list[int], user_id: int
    ) -> list[RankedItem]:
        valid = set(candidates)
        scored: dict[int, RankedItem] = {}

        for raw in get_list(data, "scores"):
            try:
                # Models echo ids in different ways ("12", "item_id 12", "Item-12"): take the number
                item_id = int(re.search(r"\d+", str(raw["item_id"])).group())
                score = min(max(float(raw["score"]), 0.0), 1.0)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue  # malformed entry
            if (
                item_id in valid and item_id not in scored
            ):  # ignore invented ids and duplicates
                scored[item_id] = RankedItem(
                    item_id, score, str(raw.get("rationale", "")).strip()
                )

        if not scored:
            logger.warning(
                "No usable scores for user %d. Reply was: %.300s",
                user_id,
                json.dumps(data, ensure_ascii=False),
            )
        elif len(scored) < len(valid):
            logger.warning(
                "LLM scored %d of %d candidates; the rest get 0",
                len(scored),
                len(valid),
            )

        ranked = [scored.get(i, RankedItem(i, 0.0)) for i in candidates]
        ranked.sort(
            key=lambda r: r.score, reverse=True
        )  # stable sort keeps candidate order on ties
        return ranked
