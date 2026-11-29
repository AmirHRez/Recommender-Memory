# RecMemory
**A memory module for agentic recommeder systems** Heavily inspired by [MemRec](https://github.com/rutgerswiselab/memrec).

On top of having access to user's history, the model can see related items and users, and what they say about the user's evolving taste.

## Getting Started
1. **Prepare your data**.

    Import your data and separate them in two plain dicts, like this:
    ```python
    user_items = {            # interaction history of each user, oldest first
        1: [10, 11, 12],
        2: [11, 12, 13],
    }
    item_metadata = {         # optional but strongly recommended: what each item is
        10: {"title": "Dune", "description": "A desert planet, politics and prophecy..."},
        11: {"title": "Emma", "description": "<p>A comedy of manners.</p>"},   # HTML is stripped
    }
    ```
    Items without metadata still work, but the LLM can't tell what they are, so results get weaker.

2. **Install the dependencies**

   via `uv`
    ```bash
    uv sync
    ```
    or install them individually with `pip`
    ```bash
    pip install pandas numpy openai rich
    ```

3. **Choose a backend**

    I used Gemini's `gemini-3.5-flash-lite` but the code works with any OpenAI-compatible API, even ollama. Just be sure to export your API key.
    ```bash
    export OPENAI_API_KEY="your.api.key"
    #or GEMINI_API_KEY if using Gemini
    ```
    As of now, there is a 15 requests-per-minute limit for gemini, since I was using the free tier. Feel free to change that in `client.py`

4. **Import and get started**
    ```python
    from recmemory import MemRec, create_client

    llm = create_client("gemini", "gemini-3.5-flash-lite")
    memrec = MemRec.from_interactions(user_items, llm, item_metadata)

    ranked = memrec.recommend(
        user_id=1,
        instruction="Cosmis Horror, or something like Bloodborne",
        candidates=[13, 14, 15], # the items to rank
    )
    for r in ranked:                                        # best first
        print(r.item_id, round(r.score, 2), r.rationale)
    ```

    `recommend` **re-ranks the candidates you give it**. Make the candidates with your own retrieval. Each result has `item_id`, a `score` between 0 and 1, and a short `rationale` that cites the collaborative evidence.

5. **Evolve**

    When the user picks something, tell the library:
 
    ```python
    memrec.record_interaction(user_id=1, item_id=ranked[0].item_id)
    ```
    
    This adds the edge to the graph and  rewrites the memory of the user, the item and the most relevant neighbors.
 

6. **Save and restore**
 
    ```python
    memrec.save("memory.json")
    memrec.load("memory.json")
    ```
    
    Only memories are saved. Keep interaction data in your own store and pass it to
    `MemRec.from_interactions` at startup.

## Evaluate on InstructRec Data

1. **Evaluation Data**
    For evaluating, I used [iAgent](https://github.com/agiresearch/iAgent)'s data that you can access from google drive [here](https://drive.google.com/drive/folders/1-3kHU9D4IH210kSYL-m2cCgWbcY5ilBI?usp=sharing)

    Once downloaded, place them in `data/iagent` directory.

    Then go ahead and run `scripts/convert.sh`. This will convert the dataset to the preferred format.

2. **Run the Evaluation**

    ```bash
    uv run python scripts/evaluate.py data/processed/instructrec-books \
        --n-users 200 --modes baseline memrec full \
        --backend gemini --model <model id> --out runs/books
    ```
    
    | Option | Meaning |
    |---|---|
    | `--modes` | any of `baseline`, `memrec`, `full`. Default: `baseline memrec` |
    | `--n-users` | random subset of the test users (default 100); `--seed` picks which (default 0) |
    | `--backend`, `--model`, `--rpm` | LLM settings |
    | `--warmup` | `full` mode: recent interactions replayed through Stage-W per user (default 3) |
    | `--out` | results folder (default `runs/<dataset name>`) |
    
    The three modes differ in what the ranking LLM sees:
    
    | Mode | Ranking sees |
    |---|---|
    | `baseline` | the request + the user's last 10 titles |
    | `memrec` | + collaborative facets from neighbors |
    | `full` | + memories updated by replaying the user's last interactions |
    
    The report prints Hit@1/3/5 and NDCG@3/5 for each mode on the users that **all** modes finished, plus a
    "random" row (what an arbitrary order would score), and a paired comparison between consecutive modes:
    
    ```
    memrec vs baseline: better on 33 users, worse on 12, same on 104 (sign test p=0.002)
    H@1 difference: +0.047 (95% CI -0.007 to +0.101)
    ```
    
    "Better" means the true item ranked higher. If the interval of the H@1 difference includes 0, the
    difference is not established at that sample size.
 
    Every finished user is saved immediately, so you can stop and run the same command again, and finished users will be skipped.

