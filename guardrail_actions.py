"""NeMo custom actions for Draftwise PII input and output rails."""
import re
from typing import Optional

from nemoguardrails.actions import action

_PATTERNS = {
    "email": re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", re.I),
    "phone": re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)"),
    "api_key": re.compile(r"\b(?:sk-|gsk_)[A-Za-z0-9_-]{16,}\b", re.I),
    "private_key": re.compile(r"-----BEGIN(?: [A-Z]+)? PRIVATE KEY-----"),
}


def _matches(value: str) -> list[str]:
    value = str(value or "")
    return [name for name, pattern in _PATTERNS.items() if pattern.search(value)]


@action(is_system_action=True)
async def detect_pii_in_input(context: Optional[dict] = None):
    """Return PII/secret categories found in the incoming user message."""
    message = context.get("user_message", "") if context else ""
    return _matches(message)


@action(is_system_action=True)
async def redact_pii_in_output(context: Optional[dict] = None):
    """Return sensitive categories found in the generated bot response."""
    response = ""
    if context:
        response = (
            context.get("bot_message")
            or context.get("response")
            or context.get("last_bot_message")
            or ""
        )
    return _matches(response)
