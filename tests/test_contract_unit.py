"""Contract tests: store backends agree, and NvidiaClient has what notes needs.

These catch caller/definition signature + method-name mismatches offline.
"""

import inspect

from nvidia_client import NvidiaClient
from store import MemoryVectorStore, PineconeStore

_STORE_METHODS = ["add_chunks", "search", "delete_source", "delete_notebook",
                  "delete_all_for_owner", "list_sources", "query",
                  "delete_by_source", "delete_by_notebook", "delete_by_owner"]


def test_store_backends_share_method_names_and_params():
    for name in _STORE_METHODS:
        assert hasattr(MemoryVectorStore, name), f"MemoryVectorStore missing {name}"
        assert hasattr(PineconeStore, name), f"PineconeStore missing {name}"
        mem = inspect.signature(getattr(MemoryVectorStore, name))
        pine = inspect.signature(getattr(PineconeStore, name))
        assert list(mem.parameters) == list(pine.parameters), (
            f"{name} params differ: {list(mem.parameters)} vs {list(pine.parameters)}")


def test_add_chunks_accepts_progress_on_both_backends():
    for cls in (MemoryVectorStore, PineconeStore):
        params = inspect.signature(cls.add_chunks).parameters
        assert "progress" in params, f"{cls.__name__}.add_chunks has no progress"


def test_nvidia_client_has_methods_notes_uses():
    # vision/notes.py calls .chat and (via _vision_transcribe) .transcribe_image
    # or .vision. All must exist on the real client.
    for name in ("chat", "vision", "transcribe_image", "available"):
        assert callable(getattr(NvidiaClient, name, None)), f"NvidiaClient missing {name}"


def test_vision_transcribe_falls_back_to_vision():
    from vision.notes import _vision_transcribe

    class OnlyVision:
        def vision(self, prompt, image_bytes, mime="image/png"):
            return "ok"

    assert _vision_transcribe(OnlyVision(), "p", b"x", mime="image/jpeg") == "ok"

    class WithTranscribe:
        def transcribe_image(self, prompt, image_bytes, mime="image/jpeg",
                             temperature=0.0):
            return "t"

    assert _vision_transcribe(WithTranscribe(), "p", b"x") == "t"
