# RecMemory
**A memory module for agentic recommeder systems** Heavily inspired by [MemRec](https://github.com/rutgerswiselab/memrec).

On top of having access to user's history, the model can see related items and users, and what they say about the user's evolving taste.

## How to install
1. first install the dependencies via `uv`
```bash
uv sync
```
or install them individually with `pip`

2. Import and get started:
```python
from recmemory import MemRec, create_client

llm = create_client("gemini", "gemini-3.5-flash-lite")

memrec = MemRec.from_interactions(
    user_items={1: [10, 11, 12], 2: [11, 12, 13]},   # {user: [item ids, oldest first]}
    llm=llm,
    item_metadata={10: {"title": "Dune", "description": "..."}},   # {item: {"title", "description"}}
)

ranked = memrec.recommend(user_id=1, instruction="cosmic horror. someting like bloodborne", candidates=[13, 14, 15])
for r in ranked:
    print(r.item_id, r.score, r.rationale)

memrec.record_interaction(1, ranked[0].item_id)  # the user chose it: memories evolve
memrec.save("memory.json")                       # memrec.load("memory.json") to restore
```

