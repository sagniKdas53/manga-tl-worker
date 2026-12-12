"""Fill QA coverage across a model chain, and record what each rung came to (refusal plan §6).

Both QA reviews walk an ordered chain of compatible models. A rung is asked only about the targets
no earlier rung answered, and every valid verdict is kept: one model's refusal or a reply missing
half the regions no longer throws away the verdicts another rung already gave.

Each rung leaves an attempt record -- model, reason code, how many verdicts it added, elapsed time
and reported tokens -- so an incomplete QA run can say *why* it is incomplete ("no compatible
endpoint", "deadline") instead of listing missing region IDs. The records go to the backend in
``qaResponseIntegrity.stages``; they carry codes and counts, never page text.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from worker.services.call_outcome import DECLINED, OPERATIONAL, PROVIDER_BLOCKED, UNREADABLE, UNUSABLE

logger = logging.getLogger(__name__)

LOCAL = None  # the chain entry for a configured local model

TRUNCATING_CAUSES = frozenset({"length", "max_tokens", "model_context_window_exceeded"})
RATE_LIMIT_CAUSES = frozenset({"rate_limited", "cooldown"})


def model_label(model: str | None) -> str:
    if model is LOCAL:
        return "local"
    return model or "provider default"


def reason_code(outcome: dict, *, answered: int, left: int) -> str:
    """One code for what a rung came to.

    ``outcome`` is the dict the call filled in: ``"call"`` (a ``CallOutcome``), ``"deadline"`` when
    the deadline wrapper gave up on it, ``"late_backlog"`` when it was not started because too many
    abandoned calls were still running, ``"refused"`` when a usable-looking reply was a decline,
    ``"unparseable"`` when it was not JSON, ``"no_model"`` when no model could be resolved.
    """
    if outcome.get("deadline"):
        return "deadline"
    if outcome.get("late_backlog"):
        return "late_backlog"
    if outcome.get("no_model"):
        return "no_model"
    if outcome.get("refused"):
        return "refused"
    call = outcome.get("call")
    kind = getattr(call, "kind", None)
    cause = getattr(call, "cause", "") or ""
    if kind == DECLINED:
        return "refused"
    if kind == PROVIDER_BLOCKED:
        return "provider_blocked"
    if kind == UNREADABLE:
        return "unreadable"
    if kind == UNUSABLE:
        return "truncated" if cause in TRUNCATING_CAUSES else "unusable"
    if kind == OPERATIONAL:
        if cause in RATE_LIMIT_CAUSES:
            return "rate_limited"
        return cause or "operational"
    if outcome.get("unparseable"):
        return "unparseable"
    if left:
        return "missing_verdict" if answered or call is not None else "no_reply"
    return "answered"


@dataclass
class StageRecord:
    """What one QA review stage asked, of whom, and how it ended."""

    stage: str
    attempts: list[dict] = field(default_factory=list)
    remaining: list[str] = field(default_factory=list)
    missing: int = 0
    complete: bool = True

    def add(self, model: str | None, reason: str, added: int, elapsed_s: float, call: Any) -> None:
        self.attempts.append(
            {
                "model": model_label(model),
                "reason": reason,
                "added": added,
                "elapsedMs": int(elapsed_s * 1000),
                "promptTokens": int(getattr(call, "prompt_tokens", 0) or 0),
                "completionTokens": int(getattr(call, "completion_tokens", 0) or 0),
            }
        )

    def as_dict(self) -> dict:
        return {
            "stage": self.stage,
            "attempts": self.attempts,
            "remaining": self.remaining,
            "missing": self.missing,
            "complete": self.complete,
        }


# ask(model, missing_target_ids, missing_uncertain_ids, outcome) -> (verdicts, checks), each keyed
# by region ID and holding only usable entries about the IDs it was asked.
Ask = Callable[[str | None, list[str], list[str], dict], tuple[dict[str, dict], dict[str, dict]]]


def fill_coverage(
    stage: str,
    chain: Sequence[str | None],
    ask: Ask,
    target_ids: Sequence[str],
    uncertain_ids: Sequence[str] = (),
) -> tuple[dict[str, dict], dict[str, dict], StageRecord]:
    """Walk ``chain`` until every target and uncertain region has an answer, or the chain ends."""
    record = StageRecord(stage)
    judged: dict[str, dict] = {}
    checked: dict[str, dict] = {}
    asked = 0
    for index, model in enumerate(chain):
        missing = [rid for rid in target_ids if rid not in judged]
        missing_uncertain = [rid for rid in uncertain_ids if rid not in checked]
        if not missing and not missing_uncertain:
            break
        if index:
            logger.warning(
                f"[QA] {stage}: asking '{model_label(model)}' about {len(missing)} unjudged region(s) "
                f"and {len(missing_uncertain)} uncertain region(s)"
            )
        outcome: dict = {}
        start = time.monotonic()
        try:
            verdicts, checks = ask(model, missing, missing_uncertain, outcome)
        except Exception as e:  # one rung failing must not lose what earlier rungs gave
            logger.error(f"[QA] {stage}: '{model_label(model)}' failed: {type(e).__name__}")
            verdicts, checks = {}, {}
            outcome.setdefault("call", None)
        elapsed = time.monotonic() - start
        asked = index + 1
        added = 0
        for rid in missing:
            if rid in verdicts:
                judged[rid] = verdicts[rid]
                added += 1
        for rid in missing_uncertain:
            if rid in checks:
                checked[rid] = checks[rid]
                added += 1
        left = len(missing) + len(missing_uncertain) - added
        record.add(model, reason_code(outcome, answered=added, left=left), added, elapsed, outcome.get("call"))
    else:
        asked = len(chain)

    record.remaining = [model_label(m) for m in chain[asked:]]
    record.missing = sum(rid not in judged for rid in target_ids) + sum(rid not in checked for rid in uncertain_ids)
    record.complete = record.missing == 0
    if not record.complete and chain:
        last = record.attempts[-1] if record.attempts else {"model": "-", "reason": "-"}
        logger.warning(
            f"[QA] {stage}: chain exhausted after {len(record.attempts)} model(s); "
            f"{record.missing} region(s) still without a verdict (last: {last['model']}, {last['reason']})"
        )
    elif not chain and (target_ids or uncertain_ids):
        logger.warning(f"[QA] {stage}: no model to ask")
    return judged, checked, record
