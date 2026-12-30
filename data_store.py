"""Single data-access layer for accounts, notebooks, sources, chats (PRD 8.3).

This is the ONLY module that talks to Supabase (Postgres via PostgREST + Storage
via the Storage REST API). Every read/write/delete is filtered by ``owner_id``
so one user can never touch another's rows — owner filtering lives here, not
scattered across the app (PRD 8.2 isolation rule; RLS in schema.sql is a second
line of defence). The Supabase SERVICE key (``sb_secret_...``) is read from the
server environment and never reaches the browser (D4).

No new Python dependency: we call Supabase's HTTP APIs with ``requests`` (already
required). If Supabase isn't configured, ``SupabaseStore.available()`` is False
and the app can fall back to the in-memory ``MemoryStore`` (also used by tests).

Deletes cascade (PRD 5, D2): removing a source/notebook/account also deletes the
matching Pinecone vectors and the Storage files. Vector deletion is delegated to
an injected ``vector_deleter`` (Stage 3's store.py) so this module holds no
Pinecone handle.

Storage path convention (prompt): ``{owner_id}/{notebook_id}/{source_id}.{ext}``.
Original filename is saved in ``sources.name``; the path in ``sources.file_path``.
"""

from __future__ import annotations

import logging
import uuid
from typing import List, Optional, Protocol

import config

logger = logging.getLogger("studymate")

UPLOADS_BUCKET = "uploads"
DEFAULT_NOTEBOOK_NAME = "My notebook"


def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()

# Explicit content types per extension — Supabase rejects a wrong/generic type
# with 400. Never send application/json or octet-stream for these.
_CONTENT_TYPES = {
    "pdf": "application/pdf", "jpg": "image/jpeg", "jpeg": "image/jpeg",
    "png": "image/png", "webp": "image/webp",
}


def _content_type_for(path: str) -> str:
    ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return _CONTENT_TYPES.get(ext, "application/octet-stream")


class StorageUploadError(Exception):
    """A Supabase Storage upload failed; carries a short user-facing message."""

    def __init__(self, message: str):
        super().__init__(message)
        self.user_message = message


class SupabaseError(Exception):
    """A Supabase REST request failed; carries a short user-facing reason."""

    def __init__(self, message: str):
        super().__init__(message)
        self.user_message = message


def _short_reason(status: int, body: str) -> str:
    """One short phrase from a PostgREST error body (no secrets)."""
    low = (body or "").lower()
    if status in (401, 403) or "permission" in low or "row-level security" in low:
        return "permission denied"
    if "foreign key" in low or "violates foreign key" in low:
        return "account not set up yet"
    if "duplicate" in low or "unique" in low:
        return "already exists"
    if status == 404 or "not found" in low:
        return "not found"
    return f"database error {status}"


def _friendly_storage_error(status: int, body: str) -> str:
    """Map a Storage error to short plain text (no secrets, no raw body leak)."""
    low = (body or "").lower()
    if status in (401, 403) or "permission" in low or "unauthorized" in low \
            or "row-level security" in low or "violates" in low:
        return "permission denied"
    if status == 404 or "not found" in low or "bucket" in low:
        return "storage bucket not found"
    if status in (413,) or "too large" in low or "payload" in low \
            or "exceeded" in low or "maximum" in low:
        return "file too large"
    if status in (415, 422) or "mime" in low or "content type" in low \
            or "not supported" in low or "unsupported" in low:
        return "unsupported file type"
    return f"storage error {status}"


# ---------------------------------------------------------------------------
# Injected collaborator: deletes vectors for a source/notebook/owner. Stage 3's
# store.py will implement this; tests pass a fake. All methods are best-effort.
# ---------------------------------------------------------------------------
class VectorDeleter(Protocol):
    def delete_by_source(self, owner_id: str, notebook_id: str, source_id: str) -> int: ...
    def delete_by_notebook(self, owner_id: str, notebook_id: str) -> int: ...
    def delete_by_owner(self, owner_id: str) -> int: ...


def storage_path(owner_id: str, notebook_id: str, source_id: str, ext: str) -> str:
    """Build the uploads path: {owner_id}/{notebook_id}/{source_id}.{ext}."""
    ext = (ext or "").lstrip(".").lower() or "bin"
    return f"{owner_id}/{notebook_id}/{source_id}.{ext}"


# ===========================================================================
# In-memory store (offline dev + tests). Same interface as SupabaseStore.
# ===========================================================================
class MemoryStore:
    def __init__(self, vector_deleter: Optional[VectorDeleter] = None):
        self.vector_deleter = vector_deleter
        self.profiles: dict = {}
        self.notebooks: dict = {}
        self.sources: dict = {}
        self.messages: list = []
        self.quiz_attempts: list = []
        self.note_checks: list = []
        self.files: dict = {}  # path -> bytes

    def available(self) -> bool:
        return True

    # -- profiles ----------------------------------------------------------
    def upsert_profile(self, owner_id: str, provider: str,
                       email: Optional[str] = None) -> dict:
        p = self.profiles.get(owner_id, {"owner_id": owner_id, "acknowledged_at": None})
        p.update({"provider": provider, "email": email})
        self.profiles[owner_id] = p
        return p

    def acknowledge(self, owner_id: str, when: str) -> None:
        if owner_id in self.profiles:
            self.profiles[owner_id]["acknowledged_at"] = when

    # -- notebooks ---------------------------------------------------------
    def list_notebooks(self, owner_id: str) -> List[dict]:
        return [n for n in self.notebooks.values() if n["owner_id"] == owner_id]

    def create_notebook(self, owner_id: str, name: str,
                        description: str = "") -> dict:
        nid = str(uuid.uuid4())
        nb = {"id": nid, "owner_id": owner_id, "name": name,
              "description": description}
        self.notebooks[nid] = nb
        return nb

    def get_or_create_default_notebook(self, owner_id: str) -> dict:
        """One default notebook per user until Stage 4 adds notebook UI."""
        existing = self.list_notebooks(owner_id)
        if existing:
            return existing[0]
        return self.create_notebook(owner_id, DEFAULT_NOTEBOOK_NAME)

    def rename_notebook(self, owner_id: str, notebook_id: str,
                        name: str, description: Optional[str] = None) -> bool:
        nb = self.notebooks.get(notebook_id)
        if not nb or nb["owner_id"] != owner_id:
            return False
        nb["name"] = name
        if description is not None:
            nb["description"] = description
        return True

    def delete_notebook(self, owner_id: str, notebook_id: str) -> bool:
        nb = self.notebooks.get(notebook_id)
        if not nb or nb["owner_id"] != owner_id:
            return False
        # Cascade: vectors, files, then rows.
        if self.vector_deleter is not None:
            try:
                self.vector_deleter.delete_by_notebook(owner_id, notebook_id)
            except Exception as e:  # pragma: no cover
                logger.warning("vector delete (notebook) failed: %s", e)
        for sid, s in list(self.sources.items()):
            if s["notebook_id"] == notebook_id and s["owner_id"] == owner_id:
                self._remove_file(s.get("file_path"))
                del self.sources[sid]
        self.messages = [m for m in self.messages
                         if not (m["notebook_id"] == notebook_id and m["owner_id"] == owner_id)]
        self.quiz_attempts = [q for q in self.quiz_attempts
                              if not (q["notebook_id"] == notebook_id and q["owner_id"] == owner_id)]
        self.note_checks = [c for c in self.note_checks
                            if not (c["notebook_id"] == notebook_id and c["owner_id"] == owner_id)]
        del self.notebooks[notebook_id]
        return True

    def touch_notebook(self, owner_id: str, notebook_id: str) -> None:
        """Record when a notebook was last opened (N2 'last opened')."""
        nb = self.notebooks.get(notebook_id)
        if nb and nb["owner_id"] == owner_id:
            nb["opened_at"] = _now_iso()

    # -- sources -----------------------------------------------------------
    def list_sources(self, owner_id: str, notebook_id: str) -> List[dict]:
        return [s for s in self.sources.values()
                if s["owner_id"] == owner_id and s["notebook_id"] == notebook_id]

    def count_sources(self, owner_id: str, notebook_id: str) -> int:
        return len(self.list_sources(owner_id, notebook_id))

    def get_source(self, owner_id: str, source_id: str) -> Optional[dict]:
        s = self.sources.get(source_id)
        return s if s and s["owner_id"] == owner_id else None

    def count_pages(self, owner_id: str) -> int:
        return sum(int(s.get("page_count") or 0)
                   for s in self.sources.values() if s["owner_id"] == owner_id)

    def add_source(self, owner_id: str, notebook_id: str, name: str,
                   file_bytes: bytes, *, source_type: str = "pdf",
                   page_count: int = 0, content_hash: str = "",
                   ext: Optional[str] = None) -> dict:
        sid = str(uuid.uuid4())
        if ext is None:
            ext = name.rsplit(".", 1)[-1] if "." in name else "bin"
        path = storage_path(owner_id, notebook_id, sid, ext)
        self._put_file(path, file_bytes)
        s = {"id": sid, "owner_id": owner_id, "notebook_id": notebook_id,
             "name": name, "source_type": source_type, "file_path": path,
             "page_count": page_count, "content_hash": content_hash,
             "status": "ready"}
        self.sources[sid] = s
        return s

    def find_source_by_hash(self, owner_id: str, notebook_id: str,
                            content_hash: str) -> Optional[dict]:
        for s in self.sources.values():
            if (s["owner_id"] == owner_id and s["notebook_id"] == notebook_id
                    and content_hash and s.get("content_hash") == content_hash):
                return s
        return None

    def delete_source(self, owner_id: str, source_id: str) -> bool:
        s = self.sources.get(source_id)
        if not s or s["owner_id"] != owner_id:
            return False
        if self.vector_deleter is not None:
            try:
                self.vector_deleter.delete_by_source(owner_id, s["notebook_id"], source_id)
            except Exception as e:  # pragma: no cover
                logger.warning("vector delete (source) failed: %s", e)
        self._remove_file(s.get("file_path"))
        del self.sources[source_id]
        return True

    # -- messages / attempts / note checks --------------------------------
    def add_message(self, owner_id: str, notebook_id: str, role: str,
                    content: str, citations=None, confidence: str = "",
                    thread_id: Optional[str] = None) -> dict:
        m = {"id": str(uuid.uuid4()), "owner_id": owner_id,
             "notebook_id": notebook_id, "thread_id": thread_id,
             "role": role, "content": content,
             "citations": citations or [], "confidence": confidence}
        self.messages.append(m)
        return m

    def list_messages(self, owner_id: str, notebook_id: str,
                      thread_id: Optional[str] = None) -> List[dict]:
        rows = [m for m in self.messages
                if m["owner_id"] == owner_id and m["notebook_id"] == notebook_id]
        if thread_id is not None:
            rows = [m for m in rows if (m.get("thread_id") or "legacy") == thread_id]
        return rows

    def list_threads(self, owner_id: str, notebook_id: str) -> List[dict]:
        """Return one summary dict per chat thread in a notebook."""
        rows = self.list_messages(owner_id, notebook_id)
        threads: dict = {}
        for m in rows:
            tid = m.get("thread_id") or "legacy"
            if tid not in threads:
                title = (m.get("content") or "Untitled chat").strip()
                if m.get("role") != "user":
                    title = "Previous chat" if tid == "legacy" else "New chat"
                threads[tid] = {"thread_id": tid, "title": title, "count": 0}
            elif threads[tid]["title"] in ("New chat", "Previous chat") and m.get("role") == "user":
                threads[tid]["title"] = (m.get("content") or "Untitled chat").strip()
            threads[tid]["count"] += 1
        return list(reversed(list(threads.values())))

    def delete_messages(self, owner_id: str, notebook_id: str) -> None:
        self.messages = [m for m in self.messages
                         if not (m["owner_id"] == owner_id
                                 and m["notebook_id"] == notebook_id)]

    def add_quiz_attempt(self, owner_id: str, notebook_id: str, question: str,
                         topic: str = "", correct: Optional[bool] = None) -> dict:
        q = {"id": str(uuid.uuid4()), "owner_id": owner_id,
             "notebook_id": notebook_id, "question": question, "topic": topic,
             "correct": correct}
        self.quiz_attempts.append(q)
        return q

    def add_note_check(self, owner_id: str, notebook_id: str, *,
                       source_id: Optional[str] = None, transcript: str = "",
                       edited_text: str = "", report: str = "") -> dict:
        c = {"id": str(uuid.uuid4()), "owner_id": owner_id,
             "notebook_id": notebook_id, "source_id": source_id,
             "transcript": transcript, "edited_text": edited_text, "report": report}
        self.note_checks.append(c)
        return c

    # -- account -----------------------------------------------------------
    def delete_account(self, owner_id: str) -> bool:
        if self.vector_deleter is not None:
            try:
                self.vector_deleter.delete_by_owner(owner_id)
            except Exception as e:  # pragma: no cover
                logger.warning("vector delete (owner) failed: %s", e)
        for sid, s in list(self.sources.items()):
            if s["owner_id"] == owner_id:
                self._remove_file(s.get("file_path"))
                del self.sources[sid]
        self.notebooks = {k: v for k, v in self.notebooks.items() if v["owner_id"] != owner_id}
        self.messages = [m for m in self.messages if m["owner_id"] != owner_id]
        self.quiz_attempts = [q for q in self.quiz_attempts if q["owner_id"] != owner_id]
        self.note_checks = [c for c in self.note_checks if c["owner_id"] != owner_id]
        self.profiles.pop(owner_id, None)
        return True

    # -- storage helpers ---------------------------------------------------
    def _put_file(self, path: str, data: bytes) -> None:
        self.files[path] = data

    def _remove_file(self, path: Optional[str]) -> None:
        if path:
            self.files.pop(path, None)

    def get_file(self, owner_id: str, path: str) -> Optional[bytes]:
        # Enforce owner prefix so one user can't read another's file.
        if not path.startswith(f"{owner_id}/"):
            return None
        return self.files.get(path)

    def rename_thread(self, owner_id: str, notebook_id: str,
                      thread_id: str, title: str) -> bool:
        """Set a custom title on all messages belonging to a chat thread."""
        clean = (title or "").strip()
        if not clean:
            return False
        updated = False
        for m in self.messages:
            if (m["owner_id"] == owner_id
                    and m["notebook_id"] == notebook_id
                    and (m.get("thread_id") or "legacy") == thread_id):
                m["thread_title"] = clean
                updated = True
        return updated

    def list_threads(self, owner_id: str, notebook_id: str) -> List[dict]:
        """Return one summary dict per chat thread in a notebook."""
        rows = self.list_messages(owner_id, notebook_id)
        threads: dict = {}
        for m in rows:
            tid = m.get("thread_id") or "legacy"
            custom = (m.get("thread_title") or "").strip()
            if tid not in threads:
                title = custom or (m.get("content") or "Untitled chat").strip()
                if not custom and m.get("role") != "user":
                    title = "Previous chat" if tid == "legacy" else "New chat"
                threads[tid] = {"thread_id": tid, "title": title, "count": 0, "has_custom": bool(custom)}
            elif custom and not threads[tid]["has_custom"]:
                threads[tid]["title"] = custom
                threads[tid]["has_custom"] = True
            elif not threads[tid]["has_custom"] and threads[tid]["title"] in ("New chat", "Previous chat") and m.get("role") == "user":
                threads[tid]["title"] = (m.get("content") or "Untitled chat").strip()
            threads[tid]["count"] += 1
        return list(reversed(list(threads.values())))


# ===========================================================================
# Supabase-backed store (HTTP via requests; no extra dependency).
# ===========================================================================
class SupabaseStore:
    """PostgREST + Storage access with the service key, owner-scoped.

    Mirrors MemoryStore's interface. Only the methods the app/tests exercise are
    wired to HTTP; the shape intentionally matches so the app code is identical
    regardless of backend.
    """

    def __init__(self, url: Optional[str] = None, service_key: Optional[str] = None,
                 vector_deleter: Optional[VectorDeleter] = None):
        self.url = (url or config.SUPABASE_URL or "").rstrip("/")
        self.key = service_key or config.SUPABASE_SERVICE_KEY
        self.vector_deleter = vector_deleter
        self._session = None

    def available(self) -> bool:
        return bool(self.url and self.key)

    # -- low-level helpers -------------------------------------------------
    def _rest(self):
        import requests

        if self._session is None:
            s = requests.Session()
            # The sb_secret_ service key goes in BOTH headers (PostgREST + GoTrue
            # convention). Server-side only.
            s.headers.update({
                "apikey": self.key,
                "Authorization": f"Bearer {self.key}",
                "Content-Type": "application/json",
            })
            self._session = s
        return self._session

    def _url(self, table: str) -> str:
        return f"{self.url}/rest/v1/{table}"

    def _check(self, r, action: str):
        """Raise SupabaseError on non-2xx, logging status + body (no secrets)."""
        if not (200 <= r.status_code < 300):
            logger.warning("Supabase %s failed %s: %s", action, r.status_code, r.text)
            raise SupabaseError(_short_reason(r.status_code, r.text))
        return r

    def _storage_url(self, path: str) -> str:
        return f"{self.url}/storage/v1/object/{UPLOADS_BUCKET}/{path}"

    def _select(self, table: str, owner_id: str, **eq) -> List[dict]:
        params = {"owner_id": f"eq.{owner_id}"}
        for k, v in eq.items():
            params[k] = f"eq.{v}"
        r = self._rest().get(self._url(table), params=params, timeout=config.LLM_TIMEOUT)
        self._check(r, f"select {table}")
        return r.json()

    def _insert(self, table: str, row: dict) -> dict:
        s = self._rest()
        r = s.post(self._url(table), json=row,
                   headers={"Prefer": "return=representation"},
                   timeout=config.LLM_TIMEOUT)
        self._check(r, f"insert {table}")
        data = r.json()
        return data[0] if isinstance(data, list) and data else row

    def _update(self, table: str, owner_id: str, match: dict, patch: dict) -> None:
        params = {"owner_id": f"eq.{owner_id}"}
        for k, v in match.items():
            params[k] = f"eq.{v}"
        r = self._rest().patch(self._url(table), params=params, json=patch,
                               timeout=config.LLM_TIMEOUT)
        self._check(r, f"update {table}")

    def _delete(self, table: str, owner_id: str, match: dict) -> None:
        params = {"owner_id": f"eq.{owner_id}"}
        for k, v in match.items():
            params[k] = f"eq.{v}"
        r = self._rest().delete(self._url(table), params=params,
                                timeout=config.LLM_TIMEOUT)
        self._check(r, f"delete {table}")

    # -- profiles ----------------------------------------------------------
    def upsert_profile(self, owner_id: str, provider: str,
                       email: Optional[str] = None) -> dict:
        s = self._rest()
        r = s.post(self._url("profiles"),
                   json={"owner_id": owner_id, "provider": provider, "email": email},
                   headers={"Prefer": "resolution=merge-duplicates,return=representation"},
                   timeout=config.LLM_TIMEOUT)
        self._check(r, "upsert profiles")
        data = r.json()
        return data[0] if isinstance(data, list) and data else {"owner_id": owner_id}

    def acknowledge(self, owner_id: str, when: str) -> None:
        self._update("profiles", owner_id, {}, {"acknowledged_at": when})

    # -- notebooks ---------------------------------------------------------
    def list_notebooks(self, owner_id: str) -> List[dict]:
        return self._select("notebooks", owner_id)

    def create_notebook(self, owner_id: str, name: str, description: str = "") -> dict:
        return self._insert("notebooks", {"owner_id": owner_id, "name": name,
                                          "description": description})

    def get_or_create_default_notebook(self, owner_id: str) -> dict:
        existing = self.list_notebooks(owner_id)
        if existing:
            return existing[0]
        return self.create_notebook(owner_id, DEFAULT_NOTEBOOK_NAME)

    def rename_notebook(self, owner_id: str, notebook_id: str, name: str,
                        description: Optional[str] = None) -> bool:
        patch = {"name": name}
        if description is not None:
            patch["description"] = description
        self._update("notebooks", owner_id, {"id": notebook_id}, patch)
        return True

    def delete_notebook(self, owner_id: str, notebook_id: str) -> bool:
        if self.vector_deleter is not None:
            try:
                self.vector_deleter.delete_by_notebook(owner_id, notebook_id)
            except Exception as e:  # pragma: no cover
                logger.warning("vector delete (notebook) failed: %s", e)
        for s in self.list_sources(owner_id, notebook_id):
            self._remove_file(s.get("file_path"))
        # FK on delete cascade handles sources/messages/etc. rows.
        self._delete("notebooks", owner_id, {"id": notebook_id})
        return True

    def touch_notebook(self, owner_id: str, notebook_id: str) -> None:
        try:
            self._update("notebooks", owner_id, {"id": notebook_id},
                        {"opened_at": _now_iso()})
        except Exception as e:  # best-effort; never block opening a notebook
            logger.debug("touch_notebook failed: %s", e)

    # -- sources -----------------------------------------------------------
    def list_sources(self, owner_id: str, notebook_id: str) -> List[dict]:
        return self._select("sources", owner_id, notebook_id=notebook_id)

    def count_sources(self, owner_id: str, notebook_id: str) -> int:
        return len(self.list_sources(owner_id, notebook_id))

    def get_source(self, owner_id: str, source_id: str) -> Optional[dict]:
        rows = self._select("sources", owner_id, id=source_id)
        return rows[0] if rows else None

    def count_pages(self, owner_id: str) -> int:
        rows = self._select("sources", owner_id)
        return sum(int(r.get("page_count") or 0) for r in rows)

    def find_source_by_hash(self, owner_id: str, notebook_id: str,
                            content_hash: str) -> Optional[dict]:
        if not content_hash:
            return None
        rows = self._select("sources", owner_id, notebook_id=notebook_id,
                            content_hash=content_hash)
        return rows[0] if rows else None

    def add_source(self, owner_id: str, notebook_id: str, name: str,
                   file_bytes: bytes, *, source_type: str = "pdf",
                   page_count: int = 0, content_hash: str = "",
                   ext: Optional[str] = None) -> dict:
        sid = str(uuid.uuid4())
        if ext is None:
            ext = name.rsplit(".", 1)[-1] if "." in name else "bin"
        path = storage_path(owner_id, notebook_id, sid, ext)
        self._put_file(path, file_bytes)
        try:
            return self._insert("sources", {
                "id": sid, "owner_id": owner_id, "notebook_id": notebook_id,
                "name": name, "source_type": source_type, "file_path": path,
                "page_count": page_count, "content_hash": content_hash,
                "status": "ready"})
        except Exception:
            # The row insert failed AFTER the file upload — delete the orphan.
            self._remove_file(path)
            raise

    def delete_source(self, owner_id: str, source_id: str) -> bool:
        rows = self._select("sources", owner_id, id=source_id)
        if not rows:
            return False
        src = rows[0]
        if self.vector_deleter is not None:
            try:
                self.vector_deleter.delete_by_source(owner_id, src["notebook_id"], source_id)
            except Exception as e:  # pragma: no cover
                logger.warning("vector delete (source) failed: %s", e)
        self._remove_file(src.get("file_path"))
        self._delete("sources", owner_id, {"id": source_id})
        return True

    # -- messages / attempts / note checks --------------------------------
    def add_message(self, owner_id: str, notebook_id: str, role: str,
                    content: str, citations=None, confidence: str = "",
                    thread_id: Optional[str] = None) -> dict:
        row = {
            "owner_id": owner_id, "notebook_id": notebook_id, "role": role,
            "content": content, "citations": citations or [], "confidence": confidence,
        }
        if thread_id is not None:
            row["thread_id"] = thread_id
        return self._insert("messages", row)

    def list_messages(self, owner_id: str, notebook_id: str,
                      thread_id: Optional[str] = None) -> List[dict]:
        rows = self._select("messages", owner_id, notebook_id=notebook_id)
        if thread_id is not None:
            rows = [m for m in rows if (m.get("thread_id") or "legacy") == thread_id]
        return rows

    def list_threads(self, owner_id: str, notebook_id: str) -> List[dict]:
        """Return one summary dict per chat thread in a notebook."""
        rows = self.list_messages(owner_id, notebook_id)
        threads: dict = {}
        for m in rows:
            tid = m.get("thread_id") or "legacy"
            if tid not in threads:
                title = (m.get("content") or "Untitled chat").strip()
                if m.get("role") != "user":
                    title = "Previous chat" if tid == "legacy" else "New chat"
                threads[tid] = {"thread_id": tid, "title": title, "count": 0}
            elif threads[tid]["title"] in ("New chat", "Previous chat") and m.get("role") == "user":
                threads[tid]["title"] = (m.get("content") or "Untitled chat").strip()
            threads[tid]["count"] += 1
        return list(reversed(list(threads.values())))

    def delete_messages(self, owner_id: str, notebook_id: str) -> None:
        self._delete("messages", owner_id, {"notebook_id": notebook_id})

    def add_quiz_attempt(self, owner_id: str, notebook_id: str, question: str,
                         topic: str = "", correct: Optional[bool] = None) -> dict:
        return self._insert("quiz_attempts", {
            "owner_id": owner_id, "notebook_id": notebook_id, "question": question,
            "topic": topic, "correct": correct})

    def add_note_check(self, owner_id: str, notebook_id: str, *,
                       source_id: Optional[str] = None, transcript: str = "",
                       edited_text: str = "", report: str = "") -> dict:
        return self._insert("note_checks", {
            "owner_id": owner_id, "notebook_id": notebook_id, "source_id": source_id,
            "transcript": transcript, "edited_text": edited_text, "report": report})

    # -- account -----------------------------------------------------------
    def delete_account(self, owner_id: str) -> bool:
        if self.vector_deleter is not None:
            try:
                self.vector_deleter.delete_by_owner(owner_id)
            except Exception as e:  # pragma: no cover
                logger.warning("vector delete (owner) failed: %s", e)
        for s in self._select("sources", owner_id):
            self._remove_file(s.get("file_path"))
        # Deleting the profile cascades to notebooks -> sources/messages/etc.
        self._delete("profiles", owner_id, {})
        return True

    # -- storage helpers ---------------------------------------------------
    def _put_file(self, path: str, data: bytes) -> None:
        s = self._rest()
        r = s.post(self._storage_url(path), data=data,
                   headers={"Authorization": f"Bearer {self.key}",
                            "apikey": self.key,
                            "Content-Type": _content_type_for(path),
                            "x-upsert": "true"},
                   timeout=config.LLM_TIMEOUT)
        if not (200 <= r.status_code < 300):
            # Log the status + body (reason) ONLY — never the key or headers.
            logger.warning("Storage upload failed %s for %s: %s",
                           r.status_code, path, r.text)
            raise StorageUploadError(_friendly_storage_error(r.status_code, r.text))

    def _remove_file(self, path: Optional[str]) -> None:
        if not path:
            return
        try:
            s = self._rest()
            s.delete(self._storage_url(path),
                     headers={"Authorization": f"Bearer {self.key}", "apikey": self.key},
                     timeout=config.LLM_TIMEOUT)
        except Exception as e:  # pragma: no cover
            logger.warning("storage delete failed for %s: %s", path, e)

    def get_file(self, owner_id: str, path: str) -> Optional[bytes]:
        if not path.startswith(f"{owner_id}/"):
            return None
        try:
            s = self._rest()
            r = s.get(self._storage_url(path),
                      headers={"Authorization": f"Bearer {self.key}", "apikey": self.key},
                      timeout=config.LLM_TIMEOUT)
            if r.status_code == 200:
                return r.content
        except Exception as e:  # pragma: no cover
            logger.warning("storage get failed for %s: %s", path, e)
        return None

    def rename_thread(self, owner_id: str, notebook_id: str,
                      thread_id: str, title: str) -> bool:
        """Set a custom title on all messages belonging to a chat thread."""
        clean = (title or "").strip()
        if not clean:
            return False
        self._update(
            "messages",
            owner_id,
            {"notebook_id": notebook_id, "thread_id": thread_id},
            {"thread_title": clean},
        )
        return True

    def list_threads(self, owner_id: str, notebook_id: str) -> List[dict]:
        """Return one summary dict per chat thread in a notebook."""
        rows = self.list_messages(owner_id, notebook_id)
        threads: dict = {}
        for m in rows:
            tid = m.get("thread_id") or "legacy"
            custom = (m.get("thread_title") or "").strip()
            if tid not in threads:
                title = custom or (m.get("content") or "Untitled chat").strip()
                if not custom and m.get("role") != "user":
                    title = "Previous chat" if tid == "legacy" else "New chat"
                threads[tid] = {"thread_id": tid, "title": title, "count": 0, "has_custom": bool(custom)}
            elif custom and not threads[tid]["has_custom"]:
                threads[tid]["title"] = custom
                threads[tid]["has_custom"] = True
            elif not threads[tid]["has_custom"] and threads[tid]["title"] in ("New chat", "Previous chat") and m.get("role") == "user":
                threads[tid]["title"] = (m.get("content") or "Untitled chat").strip()
            threads[tid]["count"] += 1
        return list(reversed(list(threads.values())))


def make_data_store(vector_deleter: Optional[VectorDeleter] = None):
    """Return SupabaseStore when configured, else an in-memory fallback."""
    sb = SupabaseStore(vector_deleter=vector_deleter)
    if sb.available():
        return sb
    logger.info("Supabase not configured; using in-memory data store.")
    return MemoryStore(vector_deleter=vector_deleter)

