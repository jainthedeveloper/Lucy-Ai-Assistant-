"""Playwright wrapper exposing LUCY's browser tools. Every tool that can change page
state (click, type_text) or leave the machine (open_url) is routed through a
PermissionGate; read-only tools still go through it so everything lands in one audit
log. This module's only job beyond dispatch is building `page_context` -- the live
evidence the gate uses to hard-block and classify -- and it is rebuilt from the actual
page on every call, including the gate's own pre-execution re-check, never cached.

click/type_text act on `ref`s returned by a prior read_page, not raw selectors: the
same ElementHandle that gets inspected in build_page_context is the one execute_fn
acts on, so there is no gap between "the element the gate approved" and "the element
that gets clicked." The element map is rebuilt on every read_page call, but ref
numbers are assigned from a monotonic per-tab counter that never resets -- e1..e12 on
the first read_page, e13.. on the next -- so a ref string is never reassigned to a
different element. A stale ref therefore either isn't in the current map at all (fails
closed, see click()/type_text()) or is the exact element it always was; it can never
silently resolve to something else just because a later snapshot's Nth visible element
happens to land at the same position.

No filesystem or shell access happens here, and none should ever be added.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from permission_gate import GateConfig, Outcome, PermissionGate, domain_of

# autocomplete values Chrome uses to mark saved-credential / payment autofill fields.
SENSITIVE_AUTOCOMPLETE = {
    "current-password", "new-password", "cc-number", "cc-name", "cc-given-name",
    "cc-family-name", "cc-exp", "cc-exp-month", "cc-exp-year", "cc-csc", "cc-type",
    "one-time-code",
}

SAFE_INPUT_TYPES = {"text", "search", ""}

INTERACTABLE_SELECTOR = "a, button, input, textarea, select, [role='button']"

ATTR_LOOKUP_TIMEOUT_MS = 2000
ACTION_TIMEOUT_MS = 8000
# Sized against Groq's free tier, not against what an article needs. That tier allows
# 8000 tokens PER MINUTE across all requests, and one research turn makes several LLM
# calls that each resend the whole conversation -- so a single fat page text gets
# re-billed on every subsequent hop and blows the minute budget. 3000 chars is roughly
# 750 tokens, which survives being resent a few times. Raise it only alongside a
# higher rate limit.
READ_PAGE_MAX_TEXT_CHARS = 3000
READ_PAGE_MAX_ELEMENTS = 30


def _gate_result_to_dict(result) -> dict:
    if result.outcome == Outcome.EXECUTED:
        payload = {"status": "executed"}
        if isinstance(result.value, dict):
            payload.update(result.value)
        return payload
    return {"status": result.outcome.value, "reason": result.reason}


def _matches_any(text: str, patterns: list[str]) -> bool:
    import re

    text = (text or "").lower()
    return any(re.search(p, text) for p in patterns)


def _describe_element(handle) -> dict:
    """Best-effort, read-only description for the element map read_page returns.
    Every lookup is independently guarded -- a single failed attribute read must not
    drop the element from the map or blow up the whole read_page call."""
    try:
        tag = (handle.evaluate("el => el.tagName || ''") or "").lower()
    except Exception:
        tag = ""
    try:
        input_type = handle.get_attribute("type")
    except Exception:
        input_type = None
    try:
        name = handle.get_attribute("name")
    except Exception:
        name = None
    try:
        text = (
            handle.evaluate(
                "el => (el.innerText || el.value || el.getAttribute('aria-label') || '').trim()"
            )
            or ""
        )[:120]
    except Exception:
        text = ""
    return {"tag": tag, "type": input_type, "name": name, "text": text}


def build_page_context(page, config: GateConfig, target_handle=None) -> dict:
    """Rebuilt fresh on every call -- this is what makes the gate's TOCTOU re-check
    meaningful. Fails closed: if the target handle can't be inspected (e.g. its node
    has gone stale between the decision and the re-check), it's treated as an
    unclassified/autofill-risky field rather than a safe one."""
    url = page.url
    try:
        has_password = page.locator('input[type="password"]').count() > 0
    except Exception:
        has_password = True  # can't prove the page is clean -> assume it isn't

    try:
        body_text = page.inner_text("body", timeout=ATTR_LOOKUP_TIMEOUT_MS)[:20000]
    except Exception:
        body_text = ""

    has_checkout_pattern = _matches_any(url, config.checkout_url_patterns) or _matches_any(
        body_text, config.purchase_text_patterns
    )

    target_is_autofill_field = False
    field_classified_safe = False
    nearby_text = ""
    target_label = ""

    if target_handle is not None:
        try:
            autocomplete = (target_handle.get_attribute("autocomplete") or "").lower()
            input_type = (target_handle.get_attribute("type") or "text").lower()
            tag = (target_handle.evaluate("el => el.tagName || ''") or "").lower()
            target_is_autofill_field = autocomplete in SENSITIVE_AUTOCOMPLETE or input_type == "password"
            field_classified_safe = (
                not target_is_autofill_field
                and input_type in SAFE_INPUT_TYPES
                and domain_of(url) not in config.sensitive_domains
            )
            try:
                visible_text = (
                    target_handle.evaluate(
                        "el => (el.innerText || el.value || el.getAttribute('aria-label') || '').trim()"
                    )
                    or ""
                )[:60]
                target_label = f"{tag} '{visible_text}'" if visible_text else tag
            except Exception:
                target_label = tag
            try:
                nearby_text = (
                    target_handle.evaluate("el => (el.closest('form, div') || el).innerText || ''") or ""
                )[:500]
            except Exception:
                nearby_text = ""
        except Exception:
            # Handle is stale/detached or otherwise uninspectable -- fail closed
            # rather than assuming it's a harmless plain-text field.
            target_is_autofill_field = True
            field_classified_safe = False

    return {
        "url": url,
        "has_password_field": has_password,
        "has_checkout_pattern": has_checkout_pattern,
        "nearby_text": nearby_text,
        "target_is_autofill_field": target_is_autofill_field,
        "field_classified_safe": field_classified_safe,
        "target_label": target_label,
    }


class BrowserTools:
    def __init__(self, gate: PermissionGate, profile_dir: Path, headless: bool = False,
                 search_provider: str = "auto"):
        from playwright.sync_api import sync_playwright

        self.gate = gate
        self.search_provider = search_provider
        self._playwright = sync_playwright().start()
        self.context = self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir), headless=headless, channel="chrome", chromium_sandbox=True
        )
        self._tabs: dict[str, "object"] = {}
        self._elements: dict[str, dict[str, "object"]] = {}  # tab_id -> {ref: ElementHandle}
        self._ref_counters: dict[str, int] = {}  # tab_id -> highest ref number assigned so far
        self._next_id = 1
        if self.context.pages:
            self._register(self.context.pages[0])

    # -- tab bookkeeping -----------------------------------------------------

    def _register(self, page) -> str:
        tab_id = f"tab{self._next_id}"
        self._next_id += 1
        self._tabs[tab_id] = page
        return tab_id

    def _page(self, tab_id: str):
        if tab_id not in self._tabs:
            raise ValueError(f"unknown tab_id {tab_id!r}")
        return self._tabs[tab_id]

    def _resolve_ref(self, tab_id: str, ref: str):
        return self._elements.get(tab_id, {}).get(ref)

    def _current_page_context(self) -> dict:
        if not self._tabs:
            return {"url": ""}
        page = list(self._tabs.values())[-1]
        try:
            return build_page_context(page, self.gate.config)
        except Exception:
            # Fail closed like build_page_context's own internal checks do: an
            # inspection failure must never look like "no page open" (url="") --
            # that silently defeats the sensitive-domain escalation in classify()
            # and writes a misleading blank URL into the audit log. `page.url` is a
            # cached property read that essentially cannot fail even when deeper
            # inspection does, so keep the real URL and mark everything else unsafe.
            try:
                url = page.url
            except Exception:
                url = "<unavailable>"
            return {
                "url": url,
                "has_password_field": True,
                "has_checkout_pattern": True,
                "target_is_autofill_field": True,
                "field_classified_safe": False,
            }

    # -- tools -----------------------------------------------------------------

    def search_web(self, query: str) -> dict:
        """LOW risk, read-only, no browser involved. Backend selection and all failure
        handling live in tools/search.py -- it never raises, so a rate-limited or
        unreachable search comes back as data LUCY can talk about."""
        from tools import search as search_mod

        def _do():
            return search_mod.search(query, provider=self.search_provider)

        result = self.gate.execute(
            "search_web", {"query": query}, get_page_context_fn=self._current_page_context, execute_fn=_do
        )
        return _gate_result_to_dict(result)

    def open_url(self, url: str, provenance: str = "unknown") -> dict:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            # Rejected before it would ever reach the gate -- log it directly so a
            # javascript:/data: attempt (e.g. from an injected page) still lands in
            # the audit trail instead of vanishing silently.
            reason = f"rejected scheme {parsed.scheme!r}; only http/https URLs are allowed"
            self.gate.log_event(
                tool="open_url", args={"url": url}, url=None,
                risk="BLOCKED", outcome="blocked", confirmed=None, reason=reason,
            )
            return {"status": "blocked", "reason": reason}

        def _do():
            page = self.context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=15000)
            tab_id = self._register(page)
            return {"tab_id": tab_id, "url": page.url, "title": page.title()}

        result = self.gate.execute(
            "open_url", {"url": url},
            get_page_context_fn=self._current_page_context,
            execute_fn=_do,
            provenance=provenance,
        )
        return _gate_result_to_dict(result)

    def open_for_user(self, url: str, provenance: str = "unknown") -> dict:
        """Open a URL in the user's OWN default browser -- visible, with their real
        profile and logins.

        Distinct from open_url, which drives LUCY's private headless Chrome. That one
        exists so she can read pages to answer questions without a window flashing up
        on every search; it is useless for "open YouTube for me", because the page
        opens somewhere the user cannot see and is logged out of everything. This is
        the one that hands a page to the human.

        Gated identically to open_url: it goes to the user's real, logged-in browser,
        so an attacker-chosen URL landing there matters more, not less."""
        import webbrowser

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            reason = f"rejected scheme {parsed.scheme!r}; only http/https URLs are allowed"
            self.gate.log_event(
                tool="open_for_user", args={"url": url}, url=None,
                risk="BLOCKED", outcome="blocked", confirmed=None, reason=reason,
            )
            return {"status": "blocked", "reason": reason}

        def _do():
            webbrowser.open(url)
            return {"opened_in": "your browser", "url": url}

        result = self.gate.execute(
            "open_for_user", {"url": url},
            get_page_context_fn=self._current_page_context,
            execute_fn=_do,
            provenance=provenance,
        )
        return _gate_result_to_dict(result)

    def read_page(self, tab_id: str, include_elements: bool = False) -> dict:
        """`include_elements` is opt-in because the element map is expensive and
        usually useless. Reading a page to answer a question needs text; only an
        actual click or type needs refs. Sending 30 refs on every read burned a large
        slice of the token budget on data the model never used -- and on a free tier
        metered per minute, those wasted tokens come straight out of how many steps a
        turn can take before it starts getting throttled."""
        page = self._page(tab_id)

        def _do():
            text = page.inner_text("body")[:READ_PAGE_MAX_TEXT_CHARS]

            if not include_elements:
                return {"title": page.title(), "url": page.url, "text": text}

            handles = page.query_selector_all(INTERACTABLE_SELECTOR)

            element_map: dict[str, "object"] = {}
            elements_out = []
            next_n = self._ref_counters.get(tab_id, 0)
            for handle in handles:
                if len(elements_out) >= READ_PAGE_MAX_ELEMENTS:
                    break
                try:
                    visible = handle.is_visible()
                except Exception:
                    visible = False
                if not visible:
                    continue
                next_n += 1
                ref = f"e{next_n}"
                element_map[ref] = handle
                elements_out.append({"ref": ref, **_describe_element(handle)})
            self._ref_counters[tab_id] = next_n

            # Replaces the whole map for this tab -- refs from a previous read_page
            # are no longer present and will fail to resolve (see _resolve_ref). Ref
            # numbers themselves are never reused (see _ref_counters), so even if a
            # later snapshot has a visible element in the same position, it gets a
            # new ref string rather than colliding with an old one.
            self._elements[tab_id] = element_map

            # elements before text, and both capped: this is what a tool result
            # looks like once serialized and truncated for the LLM (see
            # lucy.tool_result_to_message_content) -- refs must survive that cut
            # even when the page has a lot of text, or the model can only guess.
            return {"title": page.title(), "url": page.url, "elements": elements_out, "text": text}

        result = self.gate.execute(
            "read_page", {"tab_id": tab_id},
            get_page_context_fn=lambda: build_page_context(page, self.gate.config),
            execute_fn=_do,
        )
        return _gate_result_to_dict(result)

    def click(self, tab_id: str, ref: str) -> dict:
        page = self._page(tab_id)
        handle = self._resolve_ref(tab_id, ref)
        if handle is None:
            reason = "unknown or stale element ref -- call read_page again to get current refs"
            self.gate.log_event(
                tool="click", args={"tab_id": tab_id, "ref": ref}, url=page.url,
                risk="BLOCKED", outcome="blocked", confirmed=None, reason=reason,
            )
            return {"status": "blocked", "reason": reason}

        def _do():
            handle.click(timeout=ACTION_TIMEOUT_MS)
            return {"clicked": ref, "url": page.url}

        result = self.gate.execute(
            "click", {"tab_id": tab_id, "ref": ref},
            get_page_context_fn=lambda: build_page_context(page, self.gate.config, target_handle=handle),
            execute_fn=_do,
        )
        return _gate_result_to_dict(result)

    def type_text(self, tab_id: str, ref: str, text: str) -> dict:
        page = self._page(tab_id)
        handle = self._resolve_ref(tab_id, ref)
        if handle is None:
            reason = "unknown or stale element ref -- call read_page again to get current refs"
            self.gate.log_event(
                tool="type_text", args={"tab_id": tab_id, "ref": ref, "text": f"<redacted len={len(text)}>"},
                url=page.url, risk="BLOCKED", outcome="blocked", confirmed=None, reason=reason,
            )
            return {"status": "blocked", "reason": reason}

        def _do():
            handle.fill(text, timeout=ACTION_TIMEOUT_MS)
            return {"typed_into": ref, "url": page.url}

        result = self.gate.execute(
            "type_text", {"tab_id": tab_id, "ref": ref, "text": text},
            get_page_context_fn=lambda: build_page_context(page, self.gate.config, target_handle=handle),
            execute_fn=_do,
        )
        return _gate_result_to_dict(result)

    def list_tabs(self) -> dict:
        def _do():
            return {"tabs": [{"tab_id": tid, "url": p.url, "title": p.title()} for tid, p in self._tabs.items()]}

        result = self.gate.execute("list_tabs", {}, get_page_context_fn=self._current_page_context, execute_fn=_do)
        return _gate_result_to_dict(result)

    def close_tab(self, tab_id: str) -> dict:
        page = self._page(tab_id)

        def _do():
            page.close()
            del self._tabs[tab_id]
            self._elements.pop(tab_id, None)
            return {"closed": tab_id}

        result = self.gate.execute(
            "close_tab", {"tab_id": tab_id}, get_page_context_fn=self._current_page_context, execute_fn=_do
        )
        return _gate_result_to_dict(result)

    def close(self) -> None:
        self.context.close()
        self._playwright.stop()
