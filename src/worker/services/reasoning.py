"""Capability-gated reasoning controls for translation and QA (refusal plan §6).

An effort is chosen per stage in Settings ("" keeps today's behaviour) and snapshotted into each
job. This module turns that choice and the model's published reasoning capability into the two
request fields that matter: the ``reasoning`` object and the overall ``max_tokens``.

The capability comes from OpenRouter's model catalog (``reasoning.supported_efforts``,
``mandatory``, ``supports_max_tokens``), copied into ``providers.json`` by the catalog refresh as
``supportedEfforts``, ``mandatory``, ``supportsMaxTokens``. Three states, kept distinct:

- ``None``: nothing is known about the model (a custom ID, an alias). The setting is not applied;
  the request is built as before.
- ``{}``: a catalogued model that does not reason. No ``reasoning`` field is sent.
- a dict with fields: the effort is applied when the model supports it, moved to the nearest
  supported effort at or below it when it does not, and "off" is never sent to a model whose
  reasoning is mandatory.

``max_tokens`` leaves room for the visible answer: the largest of the floor,
``ceil(answer / (1 - fraction))`` and ``answer + reserve``, capped by the operator budget. The
fractions are OpenRouter's documented effort ratios: they hold for a model whose thinking budget
OpenRouter derives from ``max_tokens``. They do not hold for one that sizes its own thinking, such
as Gemini 3, where an effort becomes a thinking *level* and Google decides how many tokens it uses;
``max_tokens`` then only cuts the reply off. ``RESERVE`` is the thinking such a model is given room
for at each effort. On 2026-12-15 gemini-3.8-flash at "high" spent about 7,900 of an 8,192-token
budget on thinking on 7 QA pages of 10, and every one of those answers was cut off.
A longer timeout cannot fix a reply that spent its budget on reasoning, and a bigger budget is no
use without the time to spend it: vision QA scales its deadline with the effort too
(:func:`deadline_factor`).
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Highest to lowest, as OpenRouter orders supported_efforts.
EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
FRACTIONS = {"max": 0.95, "xhigh": 0.95, "high": 0.8, "medium": 0.5, "low": 0.2, "minimal": 0.1, "none": 0.0}

# Visible-answer estimates: the smallest QA verdict reply, one region's QA verdict (status,
# feedback, directFix and the seven escalation fields), and one translated region.
QA_ANSWER_TOKENS = 500
QA_TOKENS_PER_REGION = 200
TRANSLATION_TOKENS_PER_REGION = 200

# Thinking a model that sizes its own reasoning (thinking levels) is given room for, per effort.
# "high" matches the largest thinking budget Gemini Flash models take (24,576). OpenRouter sends
# "xhigh" to Gemini 3 as "high"; "max" and "xhigh" still get more from their own ratio (0.95).
RESERVE = {"max": 24576, "xhigh": 24576, "high": 24576, "medium": 8192, "low": 4096, "minimal": 1024, "none": 0}

# How much longer than its usual deadline a vision QA call may take at each effort. Thinking at
# "high" for ~24k tokens takes minutes, not the 55 s an answer without an effort takes.
DEADLINE_FACTORS = {"max": 5.0, "xhigh": 5.0, "high": 4.0, "medium": 2.0}

# The operator's ceiling on one call's total output, reasoning included.
MAX_OUTPUT_TOKENS_CAP = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS_CAP", "32000"))

_effort: ContextVar[str] = ContextVar("reasoning_effort", default="")
_answer_tokens: ContextVar[int | None] = ContextVar("reasoning_answer_tokens", default=None)


def normalize_effort(value: object) -> str:
    effort = str(value or "").strip().lower()
    return effort if effort in EFFORTS else ""


def bind_effort(value: object) -> Token[str]:
    """Bind this job's effort for its stage; every client built in the job reads it."""
    return _effort.set(normalize_effort(value))


def reset_effort(token: Token[str]) -> None:
    _effort.reset(token)


def current_effort() -> str:
    return _effort.get()


@contextmanager
def answer_budget(tokens: int) -> Iterator[None]:
    """The visible answer the calls inside this block need room for."""
    token = _answer_tokens.set(max(1, int(tokens)))
    try:
        yield
    finally:
        _answer_tokens.reset(token)


def current_answer_tokens(default: int = QA_ANSWER_TOKENS) -> int:
    return _answer_tokens.get() or default


def qa_answer_tokens(regions: int) -> int:
    """The visible answer one QA call needs for ``regions`` verdicts (and uncertain checks)."""
    return max(QA_ANSWER_TOKENS, QA_TOKENS_PER_REGION * max(0, int(regions)))


def deadline_factor(effort: object = None) -> float:
    """How many times its usual deadline a call made at ``effort`` (default: the bound one) gets."""
    return DEADLINE_FACTORS.get(normalize_effort(current_effort() if effort is None else effort), 1.0)


def offered_efforts(capability: dict | None) -> list[str]:
    """The efforts a person may pick for this model, highest first ("none" is off)."""
    if not capability:
        return []
    listed = capability.get("supportedEfforts")
    efforts: list[str] = [e for e in EFFORTS if e in listed] if isinstance(listed, list) else list(EFFORTS)
    if capability.get("mandatory"):
        efforts = [e for e in efforts if e != "none"]
    return efforts


@dataclass(frozen=True)
class ReasoningPlan:
    reasoning: dict | None
    max_tokens: int
    effort: str = ""
    note: str = ""


def plan_reasoning(
    capability: dict | None,
    effort: str,
    *,
    answer_tokens: int,
    floor: int,
    legacy_budget: int,
    cap: int = MAX_OUTPUT_TOKENS_CAP,
) -> ReasoningPlan:
    """The ``reasoning`` field and ``max_tokens`` for one OpenRouter call."""
    effort = normalize_effort(effort)
    legacy = ReasoningPlan({"max_tokens": legacy_budget}, floor)
    if not effort or capability is None:
        return legacy if not effort else ReasoningPlan(legacy.reasoning, floor, note="unknown_capability")
    if not capability:
        return ReasoningPlan(None, floor, note="not_a_reasoning_model")

    offered = offered_efforts(capability)
    chosen = effort
    note = ""
    if chosen not in offered:
        rank = EFFORTS.index(chosen)
        below = [e for e in offered if EFFORTS.index(e) >= rank]
        chosen = below[0] if below else (offered[-1] if offered else "")
        note = f"effort_adjusted:{effort}->{chosen or '-'}"
    if not chosen:
        return ReasoningPlan(None, floor, note="no_supported_effort")

    fraction = FRACTIONS[chosen]
    needed = math.ceil(answer_tokens / (1 - fraction)) if fraction < 1 else cap
    # A model that sizes its own thinking needs the reserve on top of the answer, whatever the ratio.
    needed = max(needed, answer_tokens + RESERVE[chosen])
    max_tokens = max(floor, needed)
    if max_tokens > cap:
        logger.warning(
            f"[Reasoning] effort={chosen} needs {needed} output tokens to leave {answer_tokens} for the answer; "
            f"capped at {cap} (reasoning may exhaust the budget)"
        )
        max_tokens = cap
        note = (note + ";" if note else "") + "budget_capped"
    return ReasoningPlan({"effort": chosen}, max_tokens, chosen, note)
