"""Per-document topic cache (storage-agnostic).

Topics are extracted ONCE when a document is ingested (see rag.suggestions) and
cached here, keyed by the document's display name. They must NOT be regenerated
on a normal page rerun.

The default backend is a small JSON sidecar under ``uploads/`` (git-ignored),
which keeps topics in local metadata for now. The interface is deliberately
tiny (get/set/delete/all) so Stage 2+ can swap in a Supabase-backed store (e.g.
a ``topics`` JSON column on the ``sources`` row) without touching callers.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Dict, List

import config

logger = logging.getLogger("studymate")

_CACHE_PATH = os.path.join(str(config._PROJECT_ROOT), "uploads", "_topics.json")


class LocalTopicsCache:
    """JSON-file topic cache keyed by source name. Storage-agnostic interface."""

    def __init__(self, path: str = _CACHE_PATH):
        self.path = path

    def _load(self) -> Dict[str, List[str]]:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {str(k): list(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("topics cache read failed: %s", e)
            return {}

    def _save(self, data: Dict[str, List[str]]) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=0)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("topics cache write failed: %s", e)

    def get(self, source_name: str) -> List[str]:
        return self._load().get(source_name, [])

    def set(self, source_name: str, topics: List[str]) -> None:
        data = self._load()
        data[source_name] = list(topics)
        self._save(data)

    def has(self, source_name: str) -> bool:
        return source_name in self._load()

    def delete(self, source_name: str) -> None:
        data = self._load()
        if source_name in data:
            del data[source_name]
            self._save(data)

    def topics_for(self, source_names: List[str]) -> List[str]:
        """Flatten topics for the given sources (dedupe, preserve order)."""
        data = self._load()
        out: List[str] = []
        seen = set()
        for name in source_names:
            for t in data.get(name, []):
                key = t.lower()
                if key not in seen:
                    seen.add(key)
                    out.append(t)
        return out

    def all_topics(self) -> List[str]:
        """Topics across every cached document (dedupe, preserve order)."""
        data = self._load()
        return self.topics_for(list(data.keys()))
