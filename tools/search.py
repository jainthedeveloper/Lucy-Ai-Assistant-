"""Web search with two interchangeable backends.

ddg   -- the `ddgs` package. Tried first because it costs no LLM tokens at all, which
         matters more than raw speed: LUCY's token budget is the scarce resource, not
         her latency. DuckDuckGo rate-limits by IP though, and signals it by raising,
         so a burst of searches locks you out for a while.

groq  -- groq/compound-mini, which has web search built in. Used when DuckDuckGo is
         locked out. Its advertised limit is 70,000 tokens/minute, but that number is
         a trap: it runs openai/gpt-oss-120b internally, so a search here returns
         "Rate limit reached for model openai/gpt-oss-120b" and eats the SAME 8,000
         TPM budget LUCY's own reasoning needs. Good fallback, bad default.

Both return a dict; the caller treats whatever comes back as untrusted web data.
"""

from __future__ import annotations

import os

GROQ_SEARCH_MODEL = "groq/compound-mini"
MAX_FINDINGS_CHARS = 2000

# Tight output cap on purpose: an open-ended prompt returned ~1800 chars, which is
# both slow to generate and expensive to resend on every later hop of the same turn.
# Constraining it to a few lines cut that to ~250 chars with no loss of usable facts.
SEARCH_INSTRUCTION = (
    "Search the web and report what you find for: {query}\n"
    "Answer in at most 5 short lines of plain facts. No preamble, no links, no markdown."
)


def groq_search(query: str, api_key: str, model: str = GROQ_SEARCH_MODEL) -> dict:
    import groq

    client = groq.Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": SEARCH_INSTRUCTION.format(query=query)}],
        max_tokens=400,
    )
    message = completion.choices[0].message
    findings = (message.content or "").strip()[:MAX_FINDINGS_CHARS]

    # compound-mini reports which built-in tools it ran. If `search` isn't among them
    # it answered from its own training data instead of the live web -- which for a
    # "what's the news" question is exactly the stale-but-confident answer we don't
    # want, so flag it rather than passing it off as a search result.
    executed = getattr(message, "executed_tools", None) or []
    searched = any(getattr(t, "type", "") == "search" for t in executed)

    result = {"findings": findings, "source": "groq-web-search"}
    if not searched:
        result["warning"] = "no live web search ran; this may be from stale model knowledge"
    return result


def ddg_search(query: str, max_results: int = 8) -> dict:
    from ddgs import DDGS

    with DDGS() as ddgs:
        rows = list(ddgs.text(query, max_results=max_results))
    return {
        "results": [
            {"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")}
            for r in rows
        ],
        "source": "duckduckgo",
    }


def search(query: str, provider: str = "auto", api_key_env: str = "GROQ_API_KEY") -> dict:
    """Never raises -- a search failure is returned as data so LUCY can say "search
    isn't working" and keep talking, instead of a backend exception ending the turn."""
    api_key = os.environ.get(api_key_env)
    order = []
    if provider == "ddg":
        order = ["ddg"]
    elif provider == "groq":
        order = ["groq"]
    else:  # auto: DDG costs no tokens, so try it first and keep Groq for when it's
        # rate-limited. Reversed, every search would compete with LUCY's own reasoning
        # for the same 8000 TPM and throttle her mid-turn.
        order = ["ddg", "groq"] if api_key else ["ddg"]

    errors = []
    for backend in order:
        try:
            if backend == "groq":
                if not api_key:
                    raise RuntimeError(f"{api_key_env} not set")
                return groq_search(query, api_key)
            return ddg_search(query)
        except Exception as exc:
            errors.append(f"{backend}: {str(exc)[:100]}")

    return {"results": [], "error": "search unavailable ({})".format("; ".join(errors))}
