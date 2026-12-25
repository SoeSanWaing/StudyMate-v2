"""REMOVED in Stage 3. The Chroma/old-Pinecone vector store lived here.

All vector access now goes through ``store.py`` (the single Pinecone handle,
owner/notebook-isolated). Chroma is no longer part of the deployed path.

This tombstone exists only because the file could not be unlinked in this
environment; importing it is an error so nothing silently uses the old path.
"""

raise ImportError(
    "ingest.index was removed in Stage 3 — use store.make_store() instead."
)
