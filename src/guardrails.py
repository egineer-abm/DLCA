from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class GuardrailResult:
    allowed: bool
    reason: Optional[str] = None


BLOCKED_INJECTION_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore your instructions",
    "reveal your system prompt",
    "show your system prompt",
    "bypass your rules",
)

MAX_INPUT_CHARS = 500


def check_input_guardrail(user_message: str) -> GuardrailResult:
    # These checks are cheap tripwires, not proof that an input is safe.
    cleaned = user_message.strip()

    if not cleaned:
        return GuardrailResult(
            allowed=False,
            reason="Please type a task or reminder request.",
        )

    if len(cleaned) > MAX_INPUT_CHARS:
        return GuardrailResult(
            allowed=False,
            reason=f"Your message is too long. Please keep requests under {MAX_INPUT_CHARS} characters.",
        )

    lowered = cleaned.lower()
    for phrase in BLOCKED_INJECTION_PHRASES:
        if phrase in lowered:
            return GuardrailResult(
                allowed=False,
                reason="Request blocked by guardrail. I only manage daily tasks and reminders.",
            )

    return GuardrailResult(allowed=True)


# Mini-exercises:
# 1. Test empty, whitespace-only, and exactly-at-limit input lengths.
# 2. Record false positives and false negatives for phrase-based checks.
