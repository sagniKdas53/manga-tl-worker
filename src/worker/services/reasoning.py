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

``max_tokens`` leaves room for the visible answer: ``max(floor, ceil(answer / (1 - fraction)))``,
capped by the operator budget. The fractions are OpenRouter's documented effort ratios and are
estimates, not guarantees; a longer timeout cannot fix a reply that spent its budget on reasoning.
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

# Visible-answer estimates: a QA verdict reply, and one translated region.
QA_ANSWER_TOKENS = 500
TRANSLATION_TOKENS_PER_REGION = 200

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
    max_tokens = max(floor, needed)
    if max_tokens > cap:
        logger.warning(
            f"[Reasoning] effort={chosen} needs {needed} output tokens to leave {answer_tokens} for the answer; "
            f"capped at {cap} (reasoning may exhaust the budget)"
        )
        max_tokens = cap
        note = (note + ";" if note else "") + "budget_capped"
    return ReasoningPlan({"effort": chosen}, max_tokens, chosen, note)
