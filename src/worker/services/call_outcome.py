"""One normalized result for every outbound model call.

``None``, a blank string or a single ``failed`` flag cannot say which of these happened, and the
pipeline must react differently to each (refusal plan, section 3):

``produced``
    A complete reply that is not a decline. It may still fail the caller's structure checks; that
    is the caller's verdict, not the transport's.
``declined``
    The model declined: Anthropic ``stop_reason: refusal``, OpenAI ``message.refusal``, a
    bracketed decline or a clear out-of-character prose decline. Routed to the refusal ladder.
``unreadable``
    The model read the source and reported it could not decipher it. OCR work, not a decline.
``provider_blocked``
    An explicit upstream policy block: a structured filter finish (``content_filter``) or a
    verified policy code in the error (``PROHIBITED_CONTENT``, ``data_inspection_failed``, ...).
    Stops the affected scope: no retry, no schema relaxation, no model switch, no auth park.
``unusable``
    A reply that must not be parsed: truncated, context exhausted, an error finish, empty, or a
    long degenerate loop. Its usage still counts.
``operational``
    No content decision was made: a rejected or parked credential, a rate limit, a deadline, a
    server error, no compatible endpoint, missing configuration. ``dispatched`` says whether a
    request actually went out; a parked or skipped rung sends nothing and spends nothing.

The model's stated reason (``reason_text``) is kept for the authorized review surfaces only.
``describe()`` is what goes in ordinary logs: codes, ids, counts, never text.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from worker.services.refusal import classify_structured

PRODUCED = "produced"
DECLINED = "declined"
UNREADABLE = "unreadable"
PROVIDER_BLOCKED = "provider_blocked"
UNUSABLE = "unusable"
OPERATIONAL = "operational"

# The operational cause for a request that was sent but whose reply never arrived (refusal plan
# section 3, ambiguous delivery). It may have run and been charged, so nothing sends it again: the
# region is reported for a person to redo, and the job is not re-queued for it.
DELIVERY_UNCERTAIN = "delivery_uncertain"

# Finish reasons that are an upstream filter, not the model talking. Gemini spells its safety
# stops in upper case on its native API; the OpenAI shim and OpenRouter say content_filter.
BLOCK_FINISHES = frozenset({"content_filter", "safety", "prohibited_content", "blocklist", "spii"})

# Finish reasons whose text must not be trusted even when it parses. Anthropic's max_tokens is
# already normalized to "length" by the client.
UNUSABLE_FINISHES = frozenset({"length", "max_tokens", "model_context_window_exceeded", "error"})

# Verified policy codes, compared case-insensitively against error codes, statuses and types --
# never against the message prose. Each was seen in a real provider error body:
#   PROHIBITED_CONTENT        Google (direct, and nested in OpenRouter's metadata.raw), a marked 403
#   SAFETY / BLOCKLIST / SPII Google's block reasons
#   data_inspection_failed    Alibaba (OpenRouter's only qwen host), a 400
#   content_policy_violation  OpenAI
#   content_filter            Azure/OpenAI error code for a filtered prompt
POLICY_CODES = frozenset(
    {
        "prohibited_content",
        "safety",
        "blocklist",
        "spii",
        "data_inspection_failed",
        "content_policy_violation",
        "content_filter",
    }
)

_NESTED_CODE = re.compile(r'"(?:code|status|type|reason)"\s*:\s*"([A-Za-z_]+)"')


def policy_code(body: str | bytes | None) -> str:
    """The verified policy code an error body carries, or "".

    Looks at structured fields only: ``error.code`` / ``status`` / ``type``, the same inside
    OpenRouter's ``metadata.raw`` (a string that may itself be JSON or an SSE ``data:`` line), and
    OpenRouter's moderation shape (``metadata.reasons`` with ``flagged_input``). Incidental words
    in a message ("inappropriate", "policy") are not evidence and are not read.
    """
    if not body:
        return ""
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    candidates: list[str] = []
    if isinstance(data, dict):
        nested = data.get("error")
        error: dict = nested if isinstance(nested, dict) else data
        for key in ("code", "status", "type"):
            value = error.get(key)
            if isinstance(value, str):
                candidates.append(value)
        metadata = error.get("metadata")
        if isinstance(metadata, dict):
            if isinstance(metadata.get("reasons"), list) and "flagged_input" in metadata:
                return "moderation_flagged"
            raw = metadata.get("raw")
            if isinstance(raw, (dict, list)):
                raw = json.dumps(raw)
            if isinstance(raw, str):
                candidates.extend(_NESTED_CODE.findall(raw))
    else:
        # Not JSON at all (a proxy's plain body). Only a quoted code field counts.
        candidates.extend(_NESTED_CODE.findall(text))
    for candidate in candidates:
        if candidate.strip().lower() in POLICY_CODES:
            return candidate.strip()
    return ""


# A unit of 1-40 characters repeated back to back. Only a long run counts (see looks_degenerate).
_REPEAT = re.compile(r"(.{1,40}?)\1{9,}", re.DOTALL)
DEGENERATE_RUN_CHARS = 400


def looks_degenerate(text: str | None) -> bool:
    """True for a long degenerate loop: one short unit repeated into a run of 400+ characters.

    Deliberately conservative. Short dialogue, a drawn-out scream, a line of SFX and repeated
    lines on one page all stay far below the run length; so does any CJK line a bubble can hold.
    No keyword blacklist and no low-entropy cutoff: those destroy legitimate lettering.
    """
    if not text or len(text) < DEGENERATE_RUN_CHARS:
        return False
    return any(match.end() - match.start() >= DEGENERATE_RUN_CHARS for match in _REPEAT.finditer(text))


@dataclass
class CallOutcome:
    """What one outbound call came to. See the module docstring for the kinds."""

    kind: str
    cause: str = ""
    provider: str = ""
    model: str = ""
    # What the provider reported answering (OpenRouter rewrites aliases). Recorded as reported,
    # never assumed equal to ``model``.
    responder: str = ""
    finish_reason: str = ""
    dispatched: bool = False
    status_code: int | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retry_after: float | None = None
    # The provider's own refusal category where it gave one; never invented.
    category: str = ""
    # The model's own stated reason. Authorized review surfaces only; never logged.
    reason_text: str = field(default="", repr=False)
    # The parsed response, when there was one. Kept for usage accounting and for callers that
    # read finish/usage; its content is only trustworthy when ``kind`` is produced.
    response: Any = field(default=None, repr=False)

    @property
    def produced(self) -> bool:
        return self.kind == PRODUCED

    @property
    def content(self) -> str | None:
        """The reply text, only when it may be used."""
        if self.kind != PRODUCED or self.response is None:
            return None
        return self.response.content

    def describe(self) -> str:
        """For ordinary logs: codes and counts only."""
        parts = [
            f"outcome={self.kind}",
            f"cause={self.cause or '-'}",
            f"provider={self.provider}",
            f"model={self.model}",
        ]
        if self.responder and self.responder != self.model:
            parts.append(f"responder={self.responder}")
        if self.finish_reason:
            parts.append(f"finish={self.finish_reason}")
        if self.status_code is not None:
            parts.append(f"status={self.status_code}")
        parts.append(f"dispatched={'yes' if self.dispatched else 'no'}")
        if self.dispatched:
            parts.append(f"tokens={self.prompt_tokens}/{self.completion_tokens}")
        return " ".join(parts)


def classify_response(response, *, provider: str, model: str, expected_json: bool) -> CallOutcome:
    """Classify a parsed reply before anything parses or heals its content.

    Order matters (plan section 3, "Validation order"): an explicit provider block first; then an
    explicit model refusal or unambiguous decline, which may explain ``finish=error``; then any
    unusable finish, even with plausible text or valid-looking JSON; then empty and degenerate
    output; only then the content's own shape.
    """
    finish = (response.finish_reason or "").strip()
    finish_key = finish.lower()
    base = {
        "provider": provider,
        "model": model,
        "responder": response.model_resolved or response.model or model,
        "finish_reason": finish,
        "dispatched": True,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "response": response,
    }
    if finish_key in BLOCK_FINISHES or response.refusal_reason == "provider_content_filter":
        return CallOutcome(PROVIDER_BLOCKED, cause=f"finish_{finish_key or 'content_filter'}", **base)
    if response.refused:
        return CallOutcome(
            DECLINED,
            cause=response.refusal_reason or "provider_refusal",
            category=response.refusal_category,
            reason_text=getattr(response, "refusal_text", "") or "",
            **base,
        )
    content = response.content or ""
    verdict = classify_structured({}, expected_json=expected_json, content=content)
    if finish_key == "error" and verdict.refused:
        return CallOutcome(DECLINED, cause=verdict.reason, **base)
    if finish_key in UNUSABLE_FINISHES:
        cause = {"length": "truncated", "max_tokens": "truncated"}.get(finish_key, finish_key)
        if finish_key == "model_context_window_exceeded":
            cause = "context_exhausted"
        return CallOutcome(UNUSABLE, cause=cause, **base)
    if not content.strip():
        return CallOutcome(UNUSABLE, cause="empty", **base)
    if verdict.refused:
        return CallOutcome(DECLINED, cause=verdict.reason, **base)
    if verdict.unreadable:
        return CallOutcome(UNREADABLE, cause=verdict.reason, **base)
    if looks_degenerate(content):
        return CallOutcome(UNUSABLE, cause="repetition", **base)
    return CallOutcome(PRODUCED, cause="", **base)
