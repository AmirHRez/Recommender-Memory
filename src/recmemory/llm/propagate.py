import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from recmemory.data.dataset import RecDataset
from recmemory.llm.client import LLMClient, get_list
from recmemory.llm.synth import CollaborativeMemory
from recmemory.memory.graph import Neighbor, UserItemGraph
from recmemory.memory.storage import MemoryStorage

logger = logging.getLogger(__name__)

# Based on the paper's Stage-W prompt (Appendix F.5, Figure 20)
PROPAGATE_PROMPT = """You are an intelligent memory management system for collaborative recommendation. \
Your task is to update the memories of a user, the item they just interacted with, and relevant \
collaborative neighbors, based on this new interaction.

Interaction: User-{user_id} has just interacted with (clicked) Item-{item_id} ({item_title}).

User preferences (extracted from collaborative memories):
{facets}

Current memory of User-{user_id}: {user_memory}
Current memory of Item-{item_id}: {item_memory}

Collaborative neighbors available for memory propagation:
{neighbors}

Your Task: write UPDATED memories for:
1. The user: combine the current memory, the preference facets and the clicked item.
2. The clicked item: what it is about and who might enjoy it.
3. Neighbors: pick only the neighbors that are RELEVANT to this interaction (similar themes or related \
topics, at most {max_neighbors}) and update their memories with the new insight. Skip the others.

Memory guidelines: concise natural language (a few sentences). Synthesize themes instead of listing titles, \
e.g. "interested in cozy mysteries with amateur sleuths". Rewrite the memory; do not just append text.

Respond with a JSON object of the form:
{{"user_memory": "...", "item_memory": "...", "neighbor_updates": [{{"neighbor_id": "User-123", "memory_update": "...", "rationale": "..."}}]}}
Use only neighbor IDs from the list above. neighbor_updates may be empty.
"""


@dataclass
class UpdateResult:
    user_updated: bool = False
    item_updated: bool = False
    neighbors_updated: list[str] = field(default_factory=list)  # IDs such as "User-12"


class Propagator:
    def __init__(
        self,
        llm: LLMClient,
        dataset: RecDataset,
        storage: MemoryStorage,
        graph: UserItemGraph,
        max_neighbor_updates: int = 5,
        max_chars: int = 600,  # cap on any single memory, so memories can't grow without limit
        neighbor_chars: int = 200,  # how much of a neighbor's memory is shown in the prompt
        recent_items: int = 3,
        on_update: Callable[[str, int, str], None]
        | None = None,  # called as (kind, id, new_text)
    ):
        self.llm = llm
        self.ds = dataset
        self.storage = storage
        self.graph = graph
        self.max_neighbor_updates = max_neighbor_updates
        self.max_chars = max_chars
        self.neighbor_chars = neighbor_chars
        self.recent_items = recent_items
        self.on_update = on_update

    # ------------------------------------------------------------------
    def propagate(
        self,
        user_id: int,
        item_id: int,
        memory: CollaborativeMemory,
        neighbors: list[Neighbor],
    ) -> UpdateResult | None:
        """One LLM call. Returns None (and changes nothing) if the reply is unusable."""
        neighbors = [n for n in neighbors if not (n.type == "item" and n.id == item_id)]
        prompt = self.build_prompt(user_id, item_id, memory, neighbors)
        try:
            data = self.llm.complete_json(prompt)
        except ValueError:
            logger.warning(
                "Propagation failed for user %d, item %d: no valid JSON",
                user_id,
                item_id,
            )
            return None
        if not isinstance(data, dict):
            logger.warning(
                "Propagation failed for user %d, item %d: unexpected reply shape",
                user_id,
                item_id,
            )
            return None

        user_text, item_text = (
            self._text(data.get("user_memory")),
            self._text(data.get("item_memory")),
        )
        if not user_text and not item_text:
            logger.warning(
                "Propagation reply for user %d had no user or item memory", user_id
            )
            return None

        result = UpdateResult()
        if user_text:
            self._apply("user", user_id, user_text)
            result.user_updated = True
        if item_text:
            self._apply("item", item_id, item_text)
            result.item_updated = True

        allowed = {
            self._neighbor_id(n): n for n in neighbors
        }  # only neighbors we actually showed
        for raw in get_list(data, "neighbor_updates"):
            if len(result.neighbors_updated) >= self.max_neighbor_updates:
                break
            if not isinstance(raw, dict):
                continue
            nid, text = (
                str(raw.get("neighbor_id", "")).strip(),
                self._text(raw.get("memory_update")),
            )
            if nid in allowed and text and nid not in result.neighbors_updated:
                self._apply(allowed[nid].type, allowed[nid].id, text)
                result.neighbors_updated.append(nid)
        return result

    # ------------------------------------------------------------------
    def build_prompt(
        self,
        user_id: int,
        item_id: int,
        memory: CollaborativeMemory,
        neighbors: list[Neighbor],
    ) -> str:
        return PROPAGATE_PROMPT.format(
            user_id=user_id,
            item_id=item_id,
            item_title=self.ds.get_title(item_id),
            facets=memory.to_text(),
            user_memory=self.storage.render_user_summary(user_id),
            item_memory=self.storage.get_item_memory(item_id)
            or self.ds.get_title(item_id),
            neighbors="\n".join(self._describe(n) for n in neighbors) or "(none)",
            max_neighbors=self.max_neighbor_updates,
        )

    def _describe(self, n: Neighbor) -> str:
        if n.type == "item":
            text = self.storage.get_item_memory(n.id) or self.ds.get_title(n.id)
        else:
            text = self.storage.get_user_memory(n.id)
            if not text:
                recent = self.graph.get_user_items(n.id)[-self.recent_items :]
                text = "recently interacted with: " + "; ".join(
                    self.ds.get_title(i) for i in recent
                )
        return f"- {self._neighbor_id(n)}: {text[: self.neighbor_chars]}"

    def _apply(self, kind: str, node_id: int, text: str):
        if kind == "user":
            self.storage.update_user_memory(node_id, text)
        else:
            self.storage.update_item_memory(node_id, text)
        if self.on_update:
            self.on_update(kind, node_id, text)

    def _text(self, value) -> str:
        return value.strip()[: self.max_chars] if isinstance(value, str) else ""

    @staticmethod
    def _neighbor_id(n: Neighbor) -> str:
        return f"{'User' if n.type == 'user' else 'Item'}-{n.id}"
