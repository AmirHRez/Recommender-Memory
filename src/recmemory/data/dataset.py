import logging
from pathlib import Path

import numpy as np
import pandas as pd

from recmemory.memory.storage import clean_text

logger = logging.getLogger(__name__)


class RecDataset:
    """
    Interaction dataset with a leave-one-out split.

    For every user with >= 3 interactions (sorted by time):
        last item           -> test target
        second-to-last item -> valid target
        everything before   -> train

    Users with < 3 interactions are skipped (they appear in no split).
    Expected TSV columns: user_id, item_id, timestamp
    (RecDataset.from_interactions builds one from your own data, with nothing held out.)
    """

    def __init__(
        self,
        data_path: Path,
        item_metadata: dict[int, dict] | None = None,
        seed: int = 42,
    ):
        self.data_path = data_path
        self.rng = np.random.default_rng(seed)
        # {item_id: {"title": ..., "description": ...}} (optional)
        self.item_metadata = item_metadata or {}
        # {user_id: instruction text} (filled by from_dir)
        self.instructions: dict[int, str] = {}
        # {user_id: [candidate item ids]} for the test split (from the InstructRec pkl)
        self.candidates: dict[int, list[int]] = {}

        self._setup(pd.read_csv(data_path, sep="\t"))

    def _setup(self, df: pd.DataFrame, holdout: bool = True):
        # Sort once; pos_from_end == 0 is the most recent interaction of each user
        df = df.sort_values(["user_id", "timestamp"], kind="stable")
        df["pos_from_end"] = df.groupby("user_id").cumcount(ascending=False)

        self.n_users = int(df["user_id"].max()) + 1
        self.n_items = int(df["item_id"].max()) + 1
        self.n_interactions = len(df)

        # Every item each user has interacted with (used to avoid false negatives)
        self.user_positives = {
            int(u): set(int(i) for i in items)
            for u, items in df.groupby("user_id")["item_id"].apply(list).items()
        }

        self._split(df, holdout)
        self._candidate_cache = {}

    @classmethod
    def from_interactions(
        cls,
        user_items: dict[int, list[int]],
        item_metadata: dict[int, dict] | None = None,
        instructions: dict[int, str] | None = None,
        seed: int = 42,
    ) -> "RecDataset":
        """
        Build a dataset from your own data, for real use rather than evaluation:
        user_items = {user_id: [item ids, oldest first]}. Nothing is held out, so the whole
        history of every user is visible (there is no valid/test split).
        """
        rows = [
            (u, i, pos)
            for u, items in user_items.items()
            for pos, i in enumerate(items)
        ]
        ds = cls.__new__(cls)
        ds.data_path = None
        ds.rng = np.random.default_rng(seed)
        ds.item_metadata = item_metadata or {}
        ds.instructions = dict(instructions or {})
        ds.candidates = {}
        ds._setup(
            pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp"]),
            holdout=False,
        )
        return ds

    @classmethod
    def from_dir(cls, data_dir: Path, seed: int = 42) -> "RecDataset":
        """
        Load a converted InstructRec folder, e.g. data/processed/instructrec-books
        (needs <name>.inter, <name>.meta, <name>.instruction where name = folder name)
        """
        data_dir = Path(data_dir)
        name = data_dir.name

        # keep_default_na=False: empty descriptions stay "" instead of becoming NaN
        meta_df = pd.read_csv(
            data_dir / f"{name}.meta", sep="\t", keep_default_na=False
        )
        item_metadata = {
            int(r["item_id"]): {
                "title": r.get("title", ""),
                "description": r.get("description", ""),
            }
            for r in meta_df.to_dict("records")
        }

        ds = cls(data_dir / f"{name}.inter", item_metadata=item_metadata, seed=seed)

        inst_df = pd.read_csv(
            data_dir / f"{name}.instruction", sep="\t", keep_default_na=False
        )
        ds.instructions = {
            int(u): str(t) for u, t in zip(inst_df["user_id"], inst_df["instruction"])
        }

        # Official test candidates: row i of the pkl is user i (same order as the converter)
        pkls = list(data_dir.glob("*_recagent.pkl"))
        if pkls:
            ranked = pd.read_pickle(pkls[0])["ranked_lists"]
            ds.candidates = {u: [int(i) for i in r] for u, r in enumerate(ranked)}
            ds._check_candidates()
        else:
            logger.warning(
                "No *_recagent.pkl in %s: test candidates will be sampled randomly",
                data_dir,
            )
        return ds

    def _check_candidates(self):
        """The test target must be inside each user's candidate list"""
        users = [u for u in self.test_data if u in self.candidates]
        missing = [u for u in users if self.test_data[u] not in self.candidates[u]]
        if missing:
            logger.warning(
                "Test target missing from candidates for %d/%d users (e.g. user %d): "
                "the split does not match the pkl",
                len(missing),
                len(users),
                missing[0],
            )

    def get_title(self, item_id: int) -> str:
        return (
            clean_text(self.item_metadata.get(item_id, {}).get("title"))
            or f"Item-{item_id}"
        )

    def get_instruction(self, user_id: int) -> str:
        return self.instructions.get(user_id, "")

    def _split(self, df: pd.DataFrame, holdout: bool = True):
        if not holdout:  # everything is training data
            self.train_df = df[["user_id", "item_id", "timestamp"]]
            self.train_data = {
                int(u): [int(i) for i in items]
                for u, items in df.groupby("user_id")["item_id"].apply(list).items()
            }
            self.valid_data, self.test_data = {}, {}
            return

        n_per_user = df.groupby("user_id")["item_id"].transform("size")
        df = df[n_per_user >= 3]

        # Kept as a DataFrame so the graph can use timestamps later
        self.train_df = df[df["pos_from_end"] >= 2][["user_id", "item_id", "timestamp"]]
        valid_df = df[df["pos_from_end"] == 1]
        test_df = df[df["pos_from_end"] == 0]

        self.train_data = {
            int(u): [int(i) for i in items]
            for u, items in self.train_df.groupby("user_id")["item_id"]
            .apply(list)
            .items()
        }
        self.valid_data = {
            int(u): int(i) for u, i in zip(valid_df["user_id"], valid_df["item_id"])
        }
        self.test_data = {
            int(u): int(i) for u, i in zip(test_df["user_id"], test_df["item_id"])
        }

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def get_train_interactions(self) -> list[tuple[int, int]]:
        """All training interactions as (user, item) pairs"""
        return [
            (int(u), int(i))
            for u, i in zip(self.train_df["user_id"], self.train_df["item_id"])
        ]

    def get_user_train_items(self, user_id: int) -> list[int]:
        return self.train_data.get(user_id, [])

    def get_user_history(self, user_id: int, split: str = "test") -> list[int]:
        """
        History available BEFORE predicting the target of `split`.
            'train' / 'valid' -> train items only
            'test'            -> train items + the valid item
        The target itself is never included (no leakage).
        """
        items = list(self.train_data.get(user_id, []))
        if split == "test" and user_id in self.valid_data:
            items.append(self.valid_data[user_id])
        return items

    def get_user_target(self, user_id: int, split: str = "test") -> int | None:
        """The ground-truth item for `split` ('valid' or 'test')"""
        return {"valid": self.valid_data, "test": self.test_data}[split].get(user_id)

    def get_eval_users(self, split: str = "test") -> list[int]:
        return list(self.valid_data if split == "valid" else self.test_data)

    # ------------------------------------------------------------------
    # Negatives and candidates
    # ------------------------------------------------------------------
    def sample_negative_items(self, user_id: int, n_samples: int) -> list[int]:
        """Sample items the user has never interacted with (rejection sampling)"""
        positives = self.user_positives.get(user_id, set())
        n_samples = min(
            n_samples, self.n_items - len(positives)
        )  # can't exceed what exists

        negatives = set()
        while len(negatives) < n_samples:
            item = int(self.rng.integers(self.n_items))
            if item not in positives:
                negatives.add(item)
        return list(negatives)

    def get_candidates(
        self, user_id: int, split: str = "test", n_candidates: int = 10
    ) -> list[int]:
        """
        Candidate list for ranking.
        - test split with a loaded pkl: the official InstructRec list (n_candidates is ignored)
        - otherwise: 1 target + (n_candidates - 1) random negatives, shuffled and cached
          so every method is evaluated on the same candidates.
        """
        if split == "test" and user_id in self.candidates:
            return self.candidates[user_id]

        key = (user_id, split, n_candidates)
        if key not in self._candidate_cache:
            target = self.get_user_target(user_id, split)
            candidates = [target] + self.sample_negative_items(
                user_id, n_candidates - 1
            )
            self.rng.shuffle(candidates)
            self._candidate_cache[key] = [int(c) for c in candidates]
        return self._candidate_cache[key]

    # ------------------------------------------------------------------
    def get_stats(self) -> dict:
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "n_interactions": self.n_interactions,
            "n_train_users": len(self.train_data),
            "n_train_interactions": len(self.train_df),
            "density": self.n_interactions / (self.n_users * self.n_items),
        }

    def __repr__(self):
        s = self.get_stats()
        return (
            f"RecDataset(users={s['n_users']}, items={s['n_items']}, "
            f"interactions={s['n_interactions']}, density={s['density']:.6f})"
        )
