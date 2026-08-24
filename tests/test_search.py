"""Backend selection and failure handling for tools/search.py.

The contract that matters: search() must NEVER raise. A backend exception that escapes
here ends the user's whole turn with a traceback instead of LUCY saying "search isn't
working" -- and DuckDuckGo signals rate-limiting by raising, so this is the common
path, not an edge case.
"""

import pytest

from tools import search as search_mod


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def test_auto_prefers_ddg_so_searching_costs_no_llm_tokens(monkeypatch):
    calls = []
    monkeypatch.setattr(search_mod, "ddg_search", lambda q, **k: (calls.append("ddg"), {"results": [], "source": "duckduckgo"})[1])
    monkeypatch.setattr(search_mod, "groq_search", lambda q, key, **k: (calls.append("groq"), {"findings": "x"})[1])

    result = search_mod.search("anything")

    assert calls == ["ddg"], "groq must not be touched while ddg works"
    assert result["source"] == "duckduckgo"


def test_auto_falls_back_to_groq_when_ddg_is_rate_limited(monkeypatch):
    def _boom(q, **k):
        raise RuntimeError("No results found.")  # how ddgs reports rate limiting

    monkeypatch.setattr(search_mod, "ddg_search", _boom)
    monkeypatch.setattr(search_mod, "groq_search", lambda q, key, **k: {"findings": "facts", "source": "groq-web-search"})

    result = search_mod.search("anything")

    assert result["source"] == "groq-web-search"
    assert result["findings"] == "facts"


def test_returns_error_data_instead_of_raising_when_every_backend_fails(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(search_mod, "ddg_search", _boom)
    monkeypatch.setattr(search_mod, "groq_search", _boom)

    result = search_mod.search("anything")

    assert result["results"] == []
    assert "search unavailable" in result["error"]
    assert "ddg" in result["error"] and "groq" in result["error"]


def test_explicit_provider_does_not_fall_back(monkeypatch):
    """Asking for one backend and silently getting the other hides the failure and,
    for groq, spends tokens the user chose ddg specifically to avoid."""
    def _boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(search_mod, "ddg_search", _boom)
    monkeypatch.setattr(search_mod, "groq_search", lambda *a, **k: {"findings": "should not be reached"})

    result = search_mod.search("anything", provider="ddg")

    assert "error" in result
    assert "groq" not in result["error"]


def test_groq_flags_answers_that_skipped_live_search(monkeypatch):
    """compound-mini can answer from training data without searching. For "what's the
    news" that's a confidently stale answer, so it has to be marked."""
    class _Msg:
        content = "some stale facts"
        executed_tools = []

    class _Choice:
        message = _Msg()

    class _Completion:
        choices = [_Choice()]

    class _Client:
        def __init__(self, api_key):
            self.chat = self

        @property
        def completions(self):
            return self

        def create(self, **kwargs):
            return _Completion()

    import sys
    import types

    fake_groq = types.ModuleType("groq")
    fake_groq.Groq = _Client
    monkeypatch.setitem(sys.modules, "groq", fake_groq)

    result = search_mod.groq_search("news", api_key="k")

    assert "warning" in result
    assert "stale" in result["warning"]


def test_no_api_key_uses_ddg_only(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    def _boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(search_mod, "ddg_search", _boom)
    monkeypatch.setattr(search_mod, "groq_search", lambda *a, **k: {"findings": "unreachable"})

    result = search_mod.search("anything")

    assert "groq" not in result["error"]
