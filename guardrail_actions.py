"""Systematic NeMo actions for Draftwise input, research, and draft screening."""
import re
from typing import Optional

from nemoguardrails.actions import action

# Keep deterministic checks as a second layer alongside NeMo's semantic Colang rails.
_PATTERNS = {
    "email": re.compile(r"(?<![\\w.+-])[\\w.+-]+@[A-Za-z0-9-]+(?:\\.[A-Za-z0-9-]+)+", re.I),
    "phone": re.compile(r"(?<!\\w)(?:\\+?\\d[\\d .()/-]{7,}\\d)(?!\\w)"),
    "ssn": re.compile(r"(?<!\\d)\\d{3}-\\d{2}-\\d{4}(?!\\d)"),
    "credit_card": re.compile(r"(?<!\\d)(?:\\d[ -]?){13,19}(?!\\d)"),
    "openai_key": re.compile(r"\\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\\b", re.I),
    "groq_key": re.compile(r"\\bgsk_[A-Za-z0-9_-]{16,}\\b", re.I),
    "private_key": re.compile(r"-----BEGIN(?: [A-Z0-9]+)? PRIVATE KEY-----"),
}


def _matches(value: str) -> list[str]:
    """Return sensitive-data categories found in text, never the matched values."""
    value = str(value or "")
    return [name for name, pattern in _PATTERNS.items() if pattern.search(value)]


def _context_text(context: Optional[dict], *keys: str) -> str:
    if not isinstance(context, dict):
        return ""
    for key in keys:
        value = context.get(key)
        if value:
            return str(value)
    return ""


@action(is_system_action=True)
async def detect_pii_in_input(context: Optional[dict] = None):
    """Systematic input action; NeMo 0.25 supplies last_user_message."""
    message = _context_text(context, "last_user_message", "user_message")
    return _matches(message)


@action(is_system_action=True)
async def redact_pii_in_output(context: Optional[dict] = None):
    """Detect sensitive data in an output-rail context (defense-in-depth helper)."""
    response = _context_text(context, "bot_message", "last_bot_message")
    return _matches(response)
