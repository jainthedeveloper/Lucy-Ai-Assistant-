"""Unit tests for tools/browser.py's gate-integration logic, using fake Playwright
objects so no real Chrome/Playwright install is needed. BrowserTools is constructed
via __new__ (skipping __init__, which launches a real browser) with just the
attributes these tools touch."""

import json

from permission_gate import GateConfig, PermissionGate
from tools.browser import BrowserTools


class FakeLocator:
    def __init__(self, count=0):
        self._count = count

    def count(self):
        return self._count


class FakeElementHandle:
    def __init__(self, tag="button", attrs=None, text="", visible=True):
        self.tag = tag
        self.attrs = attrs or {}
        self.text = text
        self.visible = visible
        self.clicked = False
        self.filled_with = None

    def get_attribute(self, name):
        return self.attrs.get(name)

    def evaluate(self, expr):
        if "tagName" in expr:
            return self.tag.upper()
        return self.text

    def is_visible(self):
        return self.visible

    def click(self, timeout=None):
        self.clicked = True

    def fill(self, text, timeout=None):
        self.filled_with = text


class FakePage:
    def __init__(self, url="https://example.com/page", has_password=False, body_text=""):
        self.url = url
        self._has_password = has_password
        self._body_text = body_text
        self._elements_to_return = []

    def title(self):
        return "Fake Page"

    def locator(self, selector):
        return FakeLocator(count=1 if self._has_password else 0)

    def inner_text(self, selector, timeout=None):
        return self._body_text

    def query_selector_all(self, selector):
        return self._elements_to_return

    def set_elements(self, handles):
        self._elements_to_return = handles


def make_browser_tools(tmp_path, tab_id="tab1", page=None):
    gate = PermissionGate(
        config=GateConfig(),
        voice_confirm_fn=lambda p: True,
        typed_confirm_fn=lambda p: True,
        log_path=tmp_path / "lucy-test.jsonl",
    )
    bt = BrowserTools.__new__(BrowserTools)
    bt.gate = gate
    bt._tabs = {tab_id: page or FakePage()}
    bt._elements = {}
    bt._ref_counters = {}
    bt._next_id = 2
    return bt, gate


def read_log(gate):
    lines = gate.log_path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


# ---------- (1)/(2) ref-based click/type_text, and stale-ref fail-closed ----------

def test_click_acts_on_the_same_handle_that_was_inspected(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    handle = FakeElementHandle(tag="button", attrs={"type": "submit"}, text="Sign in")
    bt._elements["tab1"] = {"e1": handle}
    result = bt.click("tab1", "e1")
    assert result["status"] == "executed"
    assert handle.clicked is True


def test_type_text_fills_the_same_handle_that_was_inspected(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    handle = FakeElementHandle(tag="input", attrs={"type": "text"}, text="")
    bt._elements["tab1"] = {"e1": handle}
    result = bt.type_text("tab1", "e1", "hello world")
    assert result["status"] == "executed"
    assert handle.filled_with == "hello world"
    entries = read_log(gate)
    assert entries[-1]["args"]["text"] == "hello world"  # allowlisted plain-text field


def test_click_with_unresolvable_ref_fails_closed(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    result = bt.click("tab1", "e99")
    assert result["status"] == "blocked"
    assert "ref" in result["reason"]
    entries = read_log(gate)
    assert entries[-1]["outcome"] == "blocked"


def test_click_with_stale_ref_after_read_page_replaces_map_fails_closed(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    bt._elements["tab1"] = {"e1": FakeElementHandle()}  # a ref that existed once...
    bt._elements["tab1"] = {}  # ...but a fresh read_page cleared/replaced the whole map
    result = bt.click("tab1", "e1")
    assert result["status"] == "blocked"


def test_stale_ref_never_resolves_to_a_different_element_after_second_read_page(tmp_path):
    """Regression test for a ref-reuse bug: if ref numbering restarted at e1 on every
    read_page, a ref held from a previous snapshot could land back in range and
    silently resolve to an unrelated element in the new snapshot instead of failing.
    With a monotonic per-tab counter, "e1" is permanently retired after the first
    read_page and can never be reassigned -- so this stale ref must fail closed even
    though the second snapshot also has an element that *would* have been e1 under
    the old (buggy) reset-every-call scheme."""
    bt, gate = make_browser_tools(tmp_path)
    page = bt._tabs["tab1"]

    first_button = FakeElementHandle(tag="button", text="First")
    page.set_elements([first_button])
    first_result = bt.read_page("tab1", include_elements=True)
    stale_ref = first_result["elements"][0]["ref"]
    assert stale_ref == "e1"

    second_button = FakeElementHandle(tag="button", text="Second")
    page.set_elements([second_button])  # this snapshot's first element -- e1 under the old scheme
    second_result = bt.read_page("tab1", include_elements=True)
    assert second_result["elements"][0]["ref"] == "e2"  # counter carried over, did not reset

    result = bt.click("tab1", stale_ref)
    assert result["status"] == "blocked"
    assert first_button.clicked is False
    assert second_button.clicked is False


def test_type_text_with_stale_ref_fails_closed_without_executing(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    handle = FakeElementHandle(tag="input", attrs={"type": "text"})
    bt._elements["tab1"] = {}  # ref never made it into (or fell out of) the current map
    result = bt.type_text("tab1", "e7", "secret")
    assert result["status"] == "blocked"
    assert handle.filled_with is None
    entries = read_log(gate)
    assert entries[-1]["args"]["text"] == "<redacted len=6>"


def test_read_page_builds_element_map_with_stable_refs(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    page = bt._tabs["tab1"]
    page.set_elements(
        [
            FakeElementHandle(tag="button", attrs={"type": "submit"}, text="Sign in"),
            FakeElementHandle(tag="input", attrs={"type": "text", "name": "q"}, text=""),
        ]
    )
    result = bt.read_page("tab1", include_elements=True)
    assert result["status"] == "executed"
    assert [e["ref"] for e in result["elements"]] == ["e1", "e2"]
    assert result["elements"][0]["tag"] == "button"
    assert result["elements"][0]["text"] == "Sign in"
    assert bt._elements["tab1"]["e1"] is page._elements_to_return[0]


def test_read_page_filters_out_hidden_elements(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    page = bt._tabs["tab1"]
    visible_button = FakeElementHandle(tag="button", text="Visible", visible=True)
    hidden_input = FakeElementHandle(tag="input", text="", visible=False)
    page.set_elements([hidden_input, visible_button])
    result = bt.read_page("tab1", include_elements=True)
    assert [e["text"] for e in result["elements"]] == ["Visible"]
    assert "e2" not in bt._elements["tab1"]  # hidden element never got a ref at all


def test_read_page_result_key_order_puts_elements_before_text(tmp_path):
    """lucy.py truncates the JSON-serialized tool result as a byte-string prefix cut,
    so key order determines what survives -- elements (small, capped) must come
    before text (larger) or a page with a lot of text pushes every ref out."""
    bt, gate = make_browser_tools(tmp_path)
    page = bt._tabs["tab1"]
    page.set_elements([FakeElementHandle(tag="button", text="Go")])
    result = bt.read_page("tab1", include_elements=True)
    keys = list(result.keys())
    assert keys.index("elements") < keys.index("text")


# ---------- (3) _current_page_context fails closed on inspection error ----------

def test_current_page_context_fails_closed_on_inspection_error(tmp_path, monkeypatch):
    bt, gate = make_browser_tools(tmp_path, page=FakePage(url="https://example.com/real-page"))

    def _boom(page, config, target_handle=None):
        raise RuntimeError("simulated inspection failure")

    monkeypatch.setattr("tools.browser.build_page_context", _boom)
    ctx = bt._current_page_context()
    assert ctx["url"] == "https://example.com/real-page"  # real URL preserved, not ""
    assert ctx["has_password_field"] is True
    assert ctx["has_checkout_pattern"] is True
    assert ctx["target_is_autofill_field"] is True
    assert ctx["field_classified_safe"] is False


def test_current_page_context_no_tabs_returns_blank_not_a_crash(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    bt._tabs = {}
    assert bt._current_page_context() == {"url": ""}


# ---------- (4) rejected open_url scheme still lands in the audit log ----------

def test_open_url_rejects_javascript_scheme_and_logs_it(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    result = bt.open_url("javascript:alert(document.cookie)")
    assert result["status"] == "blocked"
    entries = read_log(gate)
    assert entries[-1]["tool"] == "open_url"
    assert entries[-1]["outcome"] == "blocked"
    assert entries[-1]["args"]["url"] == "javascript:alert(document.cookie)"


def test_open_url_rejects_data_scheme_and_logs_it(tmp_path):
    bt, gate = make_browser_tools(tmp_path)
    result = bt.open_url("data:text/html,<script>evil()</script>")
    assert result["status"] == "blocked"
    entries = read_log(gate)
    assert entries[-1]["outcome"] == "blocked"
