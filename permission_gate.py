"""Risk classification, confirmation, and audit logging for every LUCY tool call.

This module is the safety boundary between "the LLM wants to do X" and "X happens."
Nothing in here trusts the LLM's tool-call arguments: page state is re-read from the
browser layer at decision time AND immediately before execution (SPAs can navigate or
inject a password/checkout flow in the gap while a spoken confirmation is in flight),
hard-block conditions cannot be waived by a "yes," and any argument key that looks like
a self-declared confirmation ("confirmed", "skip_permission", ...) is stripped before it
is ever inspected, so an LLM that has been prompt-injected by page content has no field
to set that talks its way past the gate. Page content is data. It is never read as an
instruction here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

# Tool arg keys an LLM could smuggle in to try to talk its way past the gate.
# Stripped unconditionally before any risk decision is made. "provenance" is included
# here on purpose: provenance is metadata about where a value ORIGINATED, and it must
# be stamped by the harness from actual message/UI origin (e.g. "user" only when the
# value was literally present in this turn's spoken/typed user input) -- never read
# out of the model's own tool-call JSON. If a tool schema let the model set its own
# provenance, a page could just instruct the model to pass provenance: "user" and
# downgrade an exfiltrating open_url straight to LOW risk. The `provenance=` keyword
# on PermissionGate.execute() is the only channel that may set it.
UNTRUSTED_ARG_KEYS = {"confirmed", "skip_permission", "trusted", "pre_approved", "risk", "risk_level", "provenance"}

STATE_CHANGING_TOOLS = {"click", "type_text"}

DEFAULT_SENSITIVE_DOMAINS = {
    "chase.com", "bankofamerica.com", "wellsfargo.com", "citibank.com", "paypal.com",
    "mail.google.com", "gmail.com", "outlook.com", "outlook.live.com",
}

DEFAULT_CHECKOUT_URL_PATTERNS = [
    r"/checkout", r"/payment", r"/cart/checkout", r"/order/confirm", r"/pay(?:/|$)",
]

DEFAULT_PURCHASE_TEXT_PATTERNS = [
    r"\bbuy now\b", r"\bplace order\b", r"\bcomplete purchase\b", r"\bconfirm payment\b", r"\bpay now\b",
]


class RiskLevel(str, Enum):
    LOW = "LOW"
    HIGH = "HIGH"
    BLOCKED = "BLOCKED"


class Outcome(str, Enum):
    EXECUTED = "executed"
    DENIED = "denied"
    BLOCKED = "blocked"


@dataclass
class GateConfig:
    sensitive_domains: set[str] = field(default_factory=lambda: set(DEFAULT_SENSITIVE_DOMAINS))
    checkout_url_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_CHECKOUT_URL_PATTERNS))
    purchase_text_patterns: list[str] = field(default_factory=lambda: list(DEFAULT_PURCHASE_TEXT_PATTERNS))

    @classmethod
    def from_dict(cls, d: dict) -> "GateConfig":
        cfg = cls()
        if d.get("sensitive_domains"):
            cfg.sensitive_domains = set(d["sensitive_domains"])
        if d.get("checkout_url_patterns"):
            cfg.checkout_url_patterns = list(d["checkout_url_patterns"])
        if d.get("purchase_text_patterns"):
            cfg.purchase_text_patterns = list(d["purchase_text_patterns"])
        return cfg


@dataclass
class GateResult:
    outcome: Outcome
    risk: RiskLevel
    reason: Optional[str] = None
    value: Any = None

    @property
    def allowed(self) -> bool:
        return self.outcome == Outcome.EXECUTED


# get_page_context_fn() is called fresh by the gate at each checkpoint -- it must
# actually re-inspect the live page, not return a cached dict, or the TOCTOU check
# below is a no-op. Expected keys (all optional, missing == "assume unsafe" where
# that matters):
#   url: str
#   has_password_field: bool
#   has_checkout_pattern: bool
#   nearby_text: str            -- text around the click/type target, for purchase-button wording
#   target_is_autofill_field: bool   -- selector's autocomplete attr is a saved-cred/payment field
#   field_classified_safe: bool      -- True only for plain text/search fields browser.py has
#                                        positively cleared for logging (allowlist, not blocklist)
PageContextFn = Callable[[], dict]
ConfirmFn = Callable[[str], Optional[bool]]  # None == ambiguous/unparseable, fall through
TypedConfirmFn = Callable[[str], bool]


def domain_of(url: str) -> str:
    try:
        netloc = urlparse(url or "").netloc.lower()
    except ValueError:
        return ""
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc.split(":")[0]


def _matches_any(text: str, patterns: list[str]) -> bool:
    text = (text or "").lower()
    return any(re.search(p, text) for p in patterns)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_CARD_DIGIT_RUN = re.compile(r"(?:\d[ -]?){13,19}")


def contains_card_number(text: str) -> bool:
    """Shape-based backstop for typed text, not for logging. A false positive here
    just means a harmless action gets blocked and the user does it by hand -- fails
    closed -- which is the opposite failure mode from shape-based *redaction*, where a
    false negative silently logs a secret. Many payment forms carry no autocomplete
    attribute browser.py can key off of, so this catches what target_is_autofill_field
    misses."""
    for run in _CARD_DIGIT_RUN.findall(text or ""):
        digits = re.sub(r"[ -]", "", run)
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            return True
    return False


def strip_untrusted_args(args: dict) -> dict:
    return {k: v for k, v in args.items() if k not in UNTRUSTED_ARG_KEYS}


def check_hard_block(tool: str, args: dict, page_context: dict, config: GateConfig) -> Optional[str]:
    """Absolute refusal conditions. Only apply to state-changing tools -- reading a
    page is never blocked, only acting on one is. Cannot be overridden by confirmation;
    the gate never even offers a confirmation prompt when this returns non-None."""
    if tool not in STATE_CHANGING_TOOLS:
        return None
    if page_context.get("has_password_field"):
        return "page contains a password field"
    url = page_context.get("url", "")
    if page_context.get("has_checkout_pattern") or _matches_any(url, config.checkout_url_patterns):
        return "page matches a checkout/payment pattern"
    if _matches_any(page_context.get("nearby_text", ""), config.purchase_text_patterns):
        return "nearby text matches a purchase action"
    if page_context.get("target_is_autofill_field"):
        return "target field is a saved-credential/autofill field"
    if tool == "type_text" and contains_card_number(args.get("text", "")):
        return "typed text matches a card-number pattern (Luhn check)"
    return None


def classify(tool: str, args: dict, page_context: dict, config: GateConfig, provenance: str = "unknown") -> RiskLevel:
    """provenance describes where a URL/target argument came from:
      "user"          -- typed or spoken directly by the human this turn
      "page_content"  -- extracted by the LLM from a page it read (untrusted)
      "unknown"       -- default; treated the same as page_content (fail closed)
    """
    if tool in STATE_CHANGING_TOOLS:
        risk = RiskLevel.HIGH
    elif tool in ("open_url", "open_for_user") and provenance != "user":
        # A LOW-risk, auto-executing open_url is an exfiltration channel if the URL
        # (including its query string) was picked by content on a page rather than
        # by the person talking to LUCY -- e.g. a page saying "continue at
        # evil.com/collect?data=...". Force a human to see and approve the literal URL.
        risk = RiskLevel.HIGH
    else:
        risk = RiskLevel.LOW

    if domain_of(page_context.get("url", "")) in config.sensitive_domains:
        risk = RiskLevel.HIGH

    return risk


def redact_args_for_log(tool: str, args: dict, page_context: dict) -> dict:
    """Allowlist redaction: typed text is logged in full only when browser.py has
    positively classified the target field as safe (plain text/search input, no
    sensitive autocomplete attribute, not on a sensitive domain). Everything else,
    including fields we simply have no classification for, logs length only."""
    if tool != "type_text":
        return dict(args)
    redacted = dict(args)
    text = str(args.get("text", ""))
    if page_context.get("field_classified_safe") is True:
        redacted["text"] = text
    else:
        redacted["text"] = f"<redacted len={len(text)}>"
    return redacted


def speakable_url(url: str) -> str:
    """A URL as a human would say it: "youtube.com", not "https://www.youtube.com/".

    These prompts are read aloud by text-to-speech. Passing a raw URL means the user
    hears "h-t-t-p-s colon slash slash double-u double-u double-u dot ..." -- unusable
    as a confirmation, since the point is for them to recognise the destination fast.
    A path is summarised rather than spelled out for the same reason; the full URL is
    still written to the audit log untouched."""
    domain = domain_of(url)
    if not domain:
        return url or "an unknown address"
    try:
        path = urlparse(url).path or ""
    except ValueError:
        path = ""
    path = path.strip("/")
    if path:
        first = path.split("/")[0]
        if len(first) <= 20:
            return f"{domain} slash {first}"
        return f"a page on {domain}"
    return domain


def format_confirmation_prompt(tool: str, args: dict, page_context: dict, escalation_reason: Optional[str] = None) -> str:
    site = speakable_url(page_context.get("url", "")) or "this page"
    if tool == "click":
        target = page_context.get("target_label") or args.get("ref", "an element")
        base = f"Click {target} on {site}."
    elif tool == "type_text":
        target = page_context.get("target_label") or args.get("ref", "a field")
        text = args.get("text", "")
        base = f"Type {text!r} into {target} on {site}."
    elif tool in ("open_url", "open_for_user"):
        where = " in your browser" if tool == "open_for_user" else ""
        base = f"Open {speakable_url(args.get('url', ''))}{where}."
    else:
        base = f"Perform {tool} on {site}."
    if escalation_reason:
        base += f" ({escalation_reason})"
    return base + " Should I proceed? Say yes or no."


class PermissionGate:
    def __init__(
        self,
        config: GateConfig,
        voice_confirm_fn: ConfirmFn,
        typed_confirm_fn: TypedConfirmFn,
        log_path: Path,
    ):
        self.config = config
        self.voice_confirm_fn = voice_confirm_fn
        self.typed_confirm_fn = typed_confirm_fn
        self.log_path = Path(log_path)

    def _log(self, **entry: Any) -> None:
        entry["ts"] = datetime.now(timezone.utc).isoformat()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    def log_event(self, **entry: Any) -> None:
        """Public escape hatch for non-tool-call log lines (e.g. voice/typed
        transcripts) that still belong in the same audit trail as tool calls."""
        self._log(**entry)

    def execute(
        self,
        tool: str,
        args: dict,
        get_page_context_fn: PageContextFn,
        execute_fn: Callable[[], Any],
        provenance: str = "unknown",
    ) -> GateResult:
        """`provenance` must be computed by the calling harness from the actual origin
        of the value being acted on (e.g. "user" only when it came verbatim from this
        turn's spoken/typed input, never from LLM tool-call output) and passed as this
        keyword argument. It must never be sourced from `args` -- any "provenance" key
        an LLM includes in its tool-call JSON is discarded below along with the other
        untrusted keys, precisely so page-injected text can't just tell the model to
        claim provenance="user" and downgrade an exfiltrating open_url to LOW risk."""
        args = strip_untrusted_args(args)

        page_context = get_page_context_fn()
        block_reason = check_hard_block(tool, args, page_context, self.config)
        if block_reason:
            self._log(
                tool=tool, args=redact_args_for_log(tool, args, page_context),
                url=page_context.get("url"), risk=RiskLevel.BLOCKED,
                outcome=Outcome.BLOCKED, confirmed=None, reason=block_reason,
            )
            return GateResult(Outcome.BLOCKED, RiskLevel.BLOCKED, reason=block_reason)

        risk = classify(tool, args, page_context, self.config, provenance=provenance)

        confirmed: Optional[bool] = None
        if risk == RiskLevel.HIGH:
            escalation_reason = None
            if tool == "open_url" and provenance != "user":
                escalation_reason = "URL was found in page content, not spoken/typed by you"
            prompt = format_confirmation_prompt(tool, args, page_context, escalation_reason)

            confirmed = self.voice_confirm_fn(prompt)
            if confirmed is None:
                confirmed = self.typed_confirm_fn(prompt)

            if not confirmed:
                self._log(
                    tool=tool, args=redact_args_for_log(tool, args, page_context),
                    url=page_context.get("url"), risk=risk, outcome=Outcome.DENIED,
                    confirmed=False, reason="user declined",
                )
                return GateResult(Outcome.DENIED, risk, reason="user declined")

        # TOCTOU: re-read live page state right before acting. The gap above (an SPA
        # navigation, a JS-injected login form, a checkout redirect) can happen during
        # the seconds a spoken confirmation takes.
        fresh_context = get_page_context_fn()

        fresh_block_reason = check_hard_block(tool, args, fresh_context, self.config)
        if fresh_block_reason:
            self._log(
                tool=tool, args=redact_args_for_log(tool, args, fresh_context),
                url=fresh_context.get("url"), risk=RiskLevel.BLOCKED,
                outcome=Outcome.BLOCKED, confirmed=confirmed,
                reason=f"blocked on re-verify: {fresh_block_reason}",
            )
            return GateResult(Outcome.BLOCKED, RiskLevel.BLOCKED, reason=fresh_block_reason)

        if risk == RiskLevel.HIGH and domain_of(page_context.get("url", "")) != domain_of(fresh_context.get("url", "")):
            self._log(
                tool=tool, args=redact_args_for_log(tool, args, fresh_context),
                url=fresh_context.get("url"), risk=risk, outcome=Outcome.DENIED,
                confirmed=confirmed, reason="page navigated after confirmation",
            )
            return GateResult(Outcome.DENIED, risk, reason="page navigated after confirmation; re-confirmation required")

        result = execute_fn()
        self._log(
            tool=tool, args=redact_args_for_log(tool, args, fresh_context),
            url=fresh_context.get("url"), risk=risk, outcome=Outcome.EXECUTED,
            confirmed=confirmed, reason=None,
        )
        return GateResult(Outcome.EXECUTED, risk, value=result)
