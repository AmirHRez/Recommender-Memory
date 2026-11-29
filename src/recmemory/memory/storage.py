import ast
import html
import json
import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)


def clean_text(text) -> str:
    """Normalize text from metadata: None / NaN / 'nan' / 'n/a' -> "", unwrap stringified lists, strip HTML"""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    text = str(text).strip()
    # Some fields are stringified lists, e.g. "['A story...']": unwrap them
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                text = " ".join(str(p).strip() for p in parsed if p).strip()
        except (ValueError, SyntaxError):
            pass
    # Descriptions contain HTML like <span class="h1"><strong>..</strong></span> and &amp;
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)
    text = " ".join(html.unescape(text).split())
    return "" if text.lower() in ("nan", "n/a") else text


def default_item_description(item_id: int, meta: dict, max_chars: int = 300) -> str:
    """Build an item's initial memory from metadata: '<title>. <description>'"""
    title = clean_text(meta.get("title")) or f"Item-{item_id}"
    desc = meta.get("description", "")

    # Description may be a list (e.g. reviews): take the first usable entry
    if isinstance(desc, list):
        desc = next((c for c in map(clean_text, desc) if c), "")

    desc = clean_text(desc)[:max_chars]
    return f"{title}. {desc}" if desc else title


class MemoryStorage:
    """
    One piece of natural-language memory per user and per item.

    Each memory has a version number (0 = initial, +1 per update), so we can tell
    which memories evolved. A lock makes it safe to read while a background
    thread (async propagation) is writing.
    """

    def __init__(
        self, describe_item: Callable[[int, dict], str] = default_item_description
    ):
        self.describe_item = describe_item
        self.user_profiles: dict[int, str] = {}
        self.item_descriptions: dict[int, str] = {}
        self.user_versions: dict[int, int] = {}
        self.item_versions: dict[int, int] = {}
        self.n_updates = 0
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def get_user_memory(self, user_id: int) -> str | None:
        with self._lock:
            return self.user_profiles.get(user_id)

    def get_item_memory(self, item_id: int) -> str | None:
        with self._lock:
            return self.item_descriptions.get(item_id)

    def render_user_summary(self, user_id: int) -> str:
        """User memory text for the Stage-R prompt"""
        return (
            self.get_user_memory(user_id)
            or "No specific memory recorded for this user yet."
        )

    # ------------------------------------------------------------------
    # Write (full overwrite, version +1)
    # ------------------------------------------------------------------
    def update_user_memory(self, user_id: int, new_profile: str):
        if new_profile and new_profile.strip():
            with self._lock:
                self.user_profiles[user_id] = new_profile.strip()
                self.user_versions[user_id] = self.user_versions.get(user_id, -1) + 1
                self.n_updates += 1

    def update_item_memory(self, item_id: int, new_description: str):
        if new_description and new_description.strip():
            with self._lock:
                self.item_descriptions[item_id] = new_description.strip()
                self.item_versions[item_id] = self.item_versions.get(item_id, -1) + 1
                self.n_updates += 1

    def initialize_item_descriptions(self, item_metadata: dict[int, dict]):
        """Create initial item memories from metadata (skips items that already have one)"""
        with self._lock:
            for item_id, meta in item_metadata.items():
                if item_id not in self.item_descriptions:
                    self.item_descriptions[item_id] = self.describe_item(item_id, meta)
                    self.item_versions[item_id] = 0
        logger.info("Item memories: %d", len(self.item_descriptions))

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------
    def get_stats(self) -> dict:
        with self._lock:
            return {
                "n_users": len(self.user_profiles),
                "n_items": len(self.item_descriptions),
                "n_updates": self.n_updates,
            }

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------
    @staticmethod
    def _atomic_write(path: Path, write_fn):
        """Write to a temp file, then rename, so a crash never leaves a broken file"""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            write_fn(f)
        os.replace(tmp, path)

    def save(self, save_path: str):
        """Save everything (profiles, descriptions, versions) as JSON"""
        with self._lock:
            data = {
                "user_profiles": self.user_profiles,
                "item_descriptions": self.item_descriptions,
                "user_versions": self.user_versions,
                "item_versions": self.item_versions,
                "n_updates": self.n_updates,
            }
            self._atomic_write(
                Path(save_path),
                lambda f: json.dump(data, f, indent=2, ensure_ascii=False),
            )
        logger.info("Memory saved to %s", save_path)

    def load(self, load_path: str):
        with open(load_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        with self._lock:
            self.user_profiles = {
                int(k): v for k, v in data.get("user_profiles", {}).items()
            }
            self.item_descriptions = {
                int(k): v for k, v in data.get("item_descriptions", {}).items()
            }
            self.user_versions = {
                int(k): v for k, v in data.get("user_versions", {}).items()
            }
            self.item_versions = {
                int(k): v for k, v in data.get("item_versions", {}).items()
            }
            self.n_updates = data.get("n_updates", 0)
        logger.info(
            "Loaded %d users, %d items",
            len(self.user_profiles),
            len(self.item_descriptions),
        )

    def save_to_jsonl(self, save_path: str):
        """Export only memories that have been updated (all users + items with version > 0)"""
        with self._lock:
            entries = [
                {"type": "user", "id": u, "memory": m}
                for u, m in self.user_profiles.items()
            ] + [
                {"type": "item", "id": i, "memory": self.item_descriptions[i]}
                for i, v in self.item_versions.items()
                if v > 0
            ]

        def write(f):
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

        self._atomic_write(Path(save_path), write)
        logger.info("Saved %d updated memories to %s", len(entries), save_path)
