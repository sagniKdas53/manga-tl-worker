"""The refusal ladder: recover one region without redoing its settled neighbours.

Refusal plan, sections 1 and 3. Every region starts in one contextual batch request to the
primary model P. From what that request came to, each region either settles or takes exactly one
path, and no path loops:

``declined in context by model X``
    With an eligible refusal alternate F (fallbacks on, a non-empty refusal list, a distinct model
    on the same provider that is not parked): ask F with full context, for the declined regions
    only. If F declines too, ask F again, bare, one region at a time. Without an eligible F, ask X
    bare, one region at a time. A bare decline is final: the region stays declined and visible for
    review. The refusal list sets preference, not permission: one alternate per region per job.
``format failure`` (missing, duplicate or malformed item, an answer that fails validation)
    The region alone, bare, on the same model -- once, and only if the region's single automatic
    bare request is unspent -- then each ordinary translation alternate once, in order, with full
    context. An unusable whole reply (truncated, context exhausted, error finish, empty,
    degenerate) skips the bare retry and goes straight to the ordinary alternates.
``provider block``
    Stops the region: no retry, no other model. A whole-request block is recorded once, not as a
    decline of every region it carried.
``unreadable``
    OCR work. No translation request.
``operational`` (rate limit, deadline, server error, parked credential, no endpoint)
    No content decision. The region keeps any earlier decline; otherwise it is "unavailable",
    which the handler may re-queue -- except after a reply lost in flight, which is
    "delivery_uncertain" and is never sent again automatically. A rejected or parked credential may still cross to the global
    provider through the existing authorized credential failover.

Every reply, including each recovery's, passes the same answer gate before anything is applied:
items are matched to requested regions by id, never by order; unknown ids are ignored; valid
siblings are kept. Dispatches are recorded as ``(region, model, context mode, stage)`` so a
contextual call cannot suppress the approved bare call to the same model, and nothing is asked
twice.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from worker.config import logger
from worker.services.call_outcome import (
    DECLINED,
    DELIVERY_UNCERTAIN,
    OPERATIONAL,
    PRODUCED,
    PROVIDER_BLOCKED,
    UNREADABLE,
    UNUSABLE,
    CallOutcome,
)
from worker.services.llm_client import is_provider_auth_parked
from worker.services.refusal import REFUSED, Verdict, classify_text, record_refusal_outcome

FULL = "full"
BARE = "bare"

# Stages, in the order a region can pass through them.
INITIAL = "initial"
ALTERNATE_CONTEXT = "alternate_context"
ALTERNATE_BARE = "alternate_bare"
ORIGINAL_BARE = "original_bare"
FORMAT_BARE = "format_bare"
ORDINARY_ALTERNATE = "ordinary_alternate"
CREDENTIAL_FAILOVER = "credential_failover"

# Mutually exclusive recovery outcomes for a region whose initial request declined it.
RECOVERY_OUTCOMES = ("alternate_context", "same_alternate_bare", "original_bare", "other_recovery", "not_recovered")


def refusal_alternates(job_data: dict) -> list[str]:
    """The job's ordered refusal-alternate list.

    The job's snapshot wins, including a saved empty list. Only a job queued before the backend sent
    the key (no ``tlRefusalFallbackModels`` at all) reads ``TL_REFUSAL_FALLBACK_MODELS``.
    """
    if "tlRefusalFallbackModels" in job_data:
        raw = job_data.get("tlRefusalFallbackModels")
        values = raw if isinstance(raw, list) else []
    else:
        values = os.environ.get("TL_REFUSAL_FALLBACK_MODELS", "").split(",")
    seen: list[str] = []
    for value in values:
        model = str(value or "").strip()
        if model and model not in seen:
            seen.append(model)
    return seen


def ordinary_alternates(job_data: dict, provider: str, primary: str, fallback_target=None) -> list[str]:
    """Ordinary translation alternates for format recovery, in order, on the primary's provider.

    The job's ``tlModelList`` snapshot wins; a legacy job reads the worker's ``TL_LLM_MODEL_LIST``.
    The configured fallback target (global model or ``TL_FALLBACK_MODEL``) comes last when it is on
    the same provider. Never a substitute for an empty refusal list.
    """
    if "tlModelList" in job_data:
        raw = job_data.get("tlModelList")
        values = list(raw) if isinstance(raw, list) else []
    else:
        from worker.config import TL_CONFIG

        # The worker's own list names models of the worker's own provider. A job pinned to another
        # provider must not be handed them: the request would name a model that provider does not
        # serve, and the region would end rejected without a valid model ever being tried.
        same_provider = str(getattr(TL_CONFIG, "provider", "") or "").strip().lower() == str(provider).strip().lower()
        values = list(getattr(TL_CONFIG, "llm_model_list", []) or []) if same_provider else []
    if fallback_target and fallback_target[0] == provider:
        values.append(fallback_target[2])
    seen: list[str] = []
    for value in values:
        model = str(value or "").strip()
        if model and model != primary and model not in seen:
            seen.append(model)
    return seen


def eligible_alternate(
    provider: str, declined_model: str, alternates: list[str], use_fallback_models: bool
) -> tuple[str, str] | None:
    """The first distinct eligible refusal alternate for a model on ``provider``, or None.

    Eligible: fallbacks on, the provider not parked, and a model other than ``declined_model``
    whose own route is not parked (a pinned model's rejected BYOK key parks only its pin).
    The list sets preference, not permission: only this one is ever used for a region.
    """
    if not use_fallback_models or is_provider_auth_parked(provider):
        return None
    for model in alternates:
        if model != declined_model and not is_provider_auth_parked(provider, model):
            return (provider, model)
    return None


@dataclass
class Region:
    """Where one region stands on the ladder."""

    region: dict
    rid: str
    accepted: dict | None = None
    answered_by: tuple[str, str] | None = None
    accepted_mode: str = ""
    accepted_stage: str = ""
    initial: str = ""  # what the initial request came to for this region
    declined_by: tuple[str, str] | None = None  # the latest model that declined it in context
    declined_in_context: bool = False
    alternate: tuple[str, str] | None = None  # the one refusal alternate selected for it
    alternate_considered: bool = False
    bare_spent: bool = False
    pending: str = ""  # "decline" | "format" | "unusable" | ""
    pending_model: tuple[str, str] | None = None
    pending_mode: str = ""
    ordinary_tried: list[str] = field(default_factory=list)
    failure: str | None = None  # refused | unreadable | unavailable | rejected | provider_blocked
    reasons: list[str] = field(default_factory=list)  # the model's stated reasons, first and latest kept
    stages: list[dict] = field(default_factory=list)  # (model, mode, stage, outcome) per dispatch

    @property
    def settled(self) -> bool:
        return self.accepted is not None or (self.failure is not None and not self.pending)

    def note_reason(self, reason: str) -> None:
        reason = (reason or "").strip()
        if reason and reason not in self.reasons:
            self.reasons.append(reason)

    @property
    def stated_reason(self) -> str:
        """The latest reason the model stated, for the review surfaces."""
        return self.reasons[-1] if self.reasons else ""


@dataclass
class Request:
    """One outbound request the ladder wants to make."""

    model: tuple[str, str]
    mode: str
    stage: str
    regions: list[Region]


class RecoveryLedger:
    """Thread-safe record of what was asked and what it came to, for the job's metrics."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.dispatches: dict[str, int] = {}
        self.skipped: dict[str, int] = {}
        self.batch_declines: list[dict] = []
        self.batch_blocks: list[dict] = []
        self.asked: set[tuple[str, str, str, str, str]] = set()
        # What each stage's dispatched calls cost, so a job's spend on recovery can be told apart
        # from its first pass: {stage: {"calls", "usd", "unpriced"}}.
        self.spend: dict[str, dict] = {}

    def mark(self, request: Request) -> bool:
        """Claim each (region, model, mode, stage) once. False if any was already asked."""
        keys = [(r.rid, request.model[0], request.model[1], request.mode, request.stage) for r in request.regions]
        with self.lock:
            if any(key in self.asked for key in keys):
                return False
            self.asked.update(keys)
            return True

    def count(self, stage: str, dispatched: bool) -> None:
        with self.lock:
            bucket = self.dispatches if dispatched else self.skipped
            bucket[stage] = bucket.get(stage, 0) + 1

    def charge(self, stage: str, call) -> None:
        """Add one dispatched call's cost to its stage.

        A reply that came back carries its cost (``LLMResponse.cost``, BYOK included); one that
        carries none (cost reporting off, an unpriced provider) is counted as unpriced, never as
        free. So is a reply lost in flight, or an adapter that raised, since either may have been
        billed. A request the provider rejected over HTTP (a block, a 403 refusal, a 4xx or 5xx, a
        rate limit) generated nothing and costs nothing.
        """
        if not isinstance(call, CallOutcome) or not call.dispatched:
            return
        if call.response is not None:
            cost = getattr(call.response, "cost", None)
            if isinstance(cost, (int, float)) and not isinstance(cost, bool):
                usd, unpriced = float(cost), 0
            else:
                usd, unpriced = 0.0, 1
        else:
            usd, unpriced = 0.0, int(call.cause in (DELIVERY_UNCERTAIN, "exception"))
        with self.lock:
            entry = self.spend.setdefault(stage, {"calls": 0, "usd": 0.0, "unpriced": 0})
            entry["calls"] += 1
            entry["usd"] += usd
            entry["unpriced"] += unpriced


@dataclass
class Settings:
    """What the ladder needs to know about the job, read once from its snapshot."""

    provider: str
    primary: str
    use_fallback_models: bool
    refusal_alternates: list[str]
    ordinary: list[str]
    # Called only once the pinned credential is rejected or parked: the authorized cross-provider
    # failover target, or None.
    credential_failover: Callable[[], tuple[str, str] | None] | None
    response_schema: dict
    context_str: str
    source_lang: str
    target_lang: str
    routing_strategy: str | None
    max_batch_size: int
    request_id: str
    concurrency: int
    # How the first request is made: FULL (the page's context, the automatic path) or BARE (a
    # manual "No context" redo: one bare request per region, whose decline is already final).
    initial_mode: str = "full"


class Ladder:
    """Runs the initial pass and the recovery rounds for one translation job."""

    def __init__(self, settings: Settings, regions: list[dict], chunks: list[list[dict]], *, call_batch, call_bare):
        self.s = settings
        self.call_batch = call_batch
        self.call_bare = call_bare
        self.ledger = RecoveryLedger()
        self.regions = {r["id"]: Region(region=r, rid=r["id"]) for r in regions}
        self.chunks = [[self.regions[r["id"]] for r in chunk] for chunk in chunks]
        self.prefix = f"[{settings.request_id}] "

    # --- selection -------------------------------------------------------------------------

    def _eligible_alternate(self, declined_by: tuple[str, str]) -> tuple[str, str] | None:
        """The first distinct eligible refusal alternate, or None."""
        return eligible_alternate(
            self.s.provider, declined_by[1], self.s.refusal_alternates, self.s.use_fallback_models
        )

    def _next_actions(self) -> list[Request]:
        """Group every region with pending work into the next round's requests."""
        contextual: dict[tuple[tuple[str, str], str], list[Region]] = {}
        bare: list[Request] = []
        for region in self.regions.values():
            if region.accepted is not None or not region.pending:
                continue
            if region.pending == "decline":
                declined_by = region.declined_by or (self.s.provider, self.s.primary)
                if not region.declined_in_context or region.bare_spent:
                    # A decline on a bare request is final, and so is one with the bare request spent.
                    region.pending = ""
                    region.failure = "refused"
                    continue
                if region.alternate is None and not region.alternate_considered:
                    region.alternate_considered = True
                    region.alternate = self._eligible_alternate(declined_by)
                    if region.alternate is not None:
                        contextual.setdefault((region.alternate, ALTERNATE_CONTEXT), []).append(region)
                        continue
                # The alternate declined too (it is now the declining model), or there is none:
                # one bare request, to the alternate if one was selected, else to the decliner.
                target = region.alternate or declined_by
                stage = ALTERNATE_BARE if region.alternate else ORIGINAL_BARE
                region.bare_spent = True
                bare.append(Request(target, BARE, stage, [region]))
                continue
            # A format failure, or an unusable whole reply.
            model = region.pending_model or (self.s.provider, self.s.primary)
            if region.pending == "format" and not region.bare_spent and region.pending_mode == FULL:
                region.bare_spent = True
                stage = ALTERNATE_BARE if region.alternate == model else FORMAT_BARE
                bare.append(Request(model, BARE, stage, [region]))
                continue
            nxt = next((m for m in self.s.ordinary if m not in region.ordinary_tried and m != model[1]), None)
            # A region already declined in context stays on the refusal path: an ordinary model is
            # never a substitute for the refusal list.
            if nxt is not None and self.s.use_fallback_models and not region.declined_in_context:
                region.ordinary_tried.append(nxt)
                contextual.setdefault(((self.s.provider, nxt), ORDINARY_ALTERNATE), []).append(region)
                continue
            region.pending = ""
            region.failure = region.failure if region.failure == "refused" else "rejected"
        requests = []
        for (model, stage), members in contextual.items():
            for start in range(0, len(members), self.s.max_batch_size):
                requests.append(Request(model, FULL, stage, members[start : start + self.s.max_batch_size]))
        return requests + bare

    # --- dispatch and the answer gate ------------------------------------------------------

    def _dispatch(self, request: Request):
        if not self.ledger.mark(request):
            logger.warning(f"{self.prefix}Not asking {request.model[1]} again ({request.stage}); already asked")
            return request, None, None
        outcome: dict = {}
        try:
            if request.mode == BARE:
                (region,) = request.regions
                reply = self.call_bare(region.region, request.model, outcome)
            else:
                reply = self.call_batch([r.region for r in request.regions], request.model, outcome)
        except Exception as e:
            # An adapter that raises (a 200 whose body is not JSON, say) is an operational failure
            # of *this* request: its regions get no content decision, and every sibling request in
            # the round is still settled. Re-raising here used to abort the whole ladder.
            logger.error(f"{self.prefix}{request.stage} request to {request.model[1]} raised {type(e).__name__}")
            outcome = {"call": CallOutcome(OPERATIONAL, cause="exception", model=request.model[1], dispatched=True)}
            reply = None
        call = outcome.get("call")
        dispatched = call.dispatched if isinstance(call, CallOutcome) else True
        self.ledger.count(request.stage, dispatched)
        self.ledger.charge(request.stage, call)
        return request, reply, outcome

    def _run(self, requests: list[Request]) -> None:
        if not requests:
            return
        workers = max(1, self.s.concurrency)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, self._dispatch, req) for req in requests]
            results = [future.result() for future in futures]
        for request, reply, outcome in results:
            if outcome is None:
                for region in request.regions:
                    region.pending = ""
                    region.failure = region.failure or "rejected"
                continue
            self._settle(request, reply, outcome)

    def _whole_reply_kind(self, reply, outcome: dict) -> tuple[str, str, str]:
        """(kind, cause, stated reason) for a request that returned no usable text."""
        call = outcome.get("call")
        if isinstance(call, CallOutcome):
            return call.kind, call.cause, call.reason_text
        verdict = outcome.get("verdict")
        if isinstance(verdict, Verdict):
            return (DECLINED if verdict.refused else UNREADABLE), verdict.reason, ""
        return OPERATIONAL, "no_answer", ""

    def _settle(self, request: Request, reply, outcome: dict) -> None:
        model = outcome.get("answeredBy") or request.model
        if reply is None:
            kind, cause, reason = self._whole_reply_kind(reply, outcome)
            self._settle_whole(request, kind, cause, reason)
            return
        items = _parse_items(reply)
        if items is None:
            for region in request.regions:
                self._record(region, request, "unusable:unparseable")
                self._format(region, request, unusable=True)
            return
        by_id: dict[str, list[dict]] = {}
        for item in items:
            rid = item.get("id")
            if isinstance(rid, str) and rid in {r.rid for r in request.regions}:
                by_id.setdefault(rid, []).append(item)
        for region in request.regions:
            found = by_id.get(region.rid) or []
            if len(found) != 1:
                self._record(region, request, "missing" if not found else "duplicate")
                self._format(region, request)
                continue
            self._settle_item(region, request, model, found[0])

    def _settle_whole(self, request: Request, kind: str, cause: str, reason: str) -> None:
        if kind == PROVIDER_BLOCKED:
            with self.ledger.lock:
                self.ledger.batch_blocks.append(
                    {"stage": request.stage, "model": request.model[1], "regions": [r.rid for r in request.regions]}
                )
            for region in request.regions:
                self._record(region, request, f"blocked:{cause}")
                region.pending = ""
                region.failure = "provider_blocked"
            return
        if kind == DECLINED:
            if len(request.regions) > 1:
                # One observation for the request, not N declared item refusals.
                with self.ledger.lock:
                    self.ledger.batch_declines.append(
                        {"stage": request.stage, "model": request.model[1], "regions": [r.rid for r in request.regions]}
                    )
            for region in request.regions:
                self._record(region, request, f"declined:{cause}")
                region.note_reason(reason)
                self._decline(region, request)
            return
        if kind == UNREADABLE and len(request.regions) == 1:
            (region,) = request.regions
            self._record(region, request, f"unreadable:{cause}")
            region.pending = ""
            region.failure = "unreadable"
            return
        if kind in (UNUSABLE, UNREADABLE):
            for region in request.regions:
                self._record(region, request, f"unusable:{cause}")
                self._format(region, request, unusable=True)
            return
        # Operational: no content decision was made.
        for region in request.regions:
            self._record(region, request, f"operational:{cause}")
            if request.stage == INITIAL and cause in ("auth_rejected", "auth_parked") and self.s.credential_failover:
                region.pending = "failover"
                continue
            region.pending = ""
            if region.declined_in_context:
                region.failure = "refused"
            elif cause == DELIVERY_UNCERTAIN:
                # Sent, reply lost: it may have run and been charged. Not "unavailable", which the
                # handler re-queues -- that would send it again. A person redoes it, or not.
                region.failure = DELIVERY_UNCERTAIN
            elif region.failure not in ("refused", "rejected"):
                # A content verdict from an earlier rung stands: re-running the job would ask the
                # same question of the same models. Only a region nobody judged is worth a retry.
                region.failure = "unavailable"

    def _settle_item(self, region: Region, request: Request, model, item: dict) -> None:
        translation = item.get("translation")
        text = translation.strip() if isinstance(translation, str) else ""
        refused = item.get("refused")
        refused = refused if isinstance(refused, bool) else str(refused).strip().lower() == "true"
        reason = item.get("refusalReason")
        if not isinstance(reason, str) or not reason.strip():
            reason = item.get("reason")
        reason = reason.strip() if isinstance(reason, str) else ""
        if refused and not text:
            record_refusal_outcome(model[0], model[1], Verdict(REFUSED, "declared_refusal"), stage=request.stage)
            self._record(region, request, "declined:declared_refusal")
            region.note_reason(reason)
            self._decline(region, request)
            return
        if not text or not isinstance(translation, str):
            self._record(region, request, "malformed")
            self._format(region, request)
            return
        verdict = classify_text(text)
        if verdict.refused:
            record_refusal_outcome(model[0], model[1], verdict, stage=request.stage)
            self._record(region, request, f"declined:{verdict.reason}")
            self._decline(region, request)
            return
        if verdict.unreadable:
            self._record(region, request, f"unreadable:{verdict.reason}")
            region.pending = ""
            region.failure = "unreadable"
            return
        from worker.services.translation import _score_or_default, is_valid_translation

        if not is_valid_translation(region.region["text"], text, request_id=self.s.request_id):
            self._record(region, request, "invalid")
            self._format(region, request)
            return
        if refused:
            # Marked refused but translated: a model hedging. The translation is kept and the
            # reason recorded as a note rather than thrown away.
            region.note_reason(reason)
        self._record(region, request, "translated")
        region.accepted = {
            "translatedText": text,
            "translationNotes": item.get("translationNotes") or "",
            "emotion": item.get("emotion") or "",
            "tone": item.get("tone") or "",
            "translationScore": _score_or_default(item.get("translationScore")),
        }
        region.answered_by = (str(model[0]), str(model[1]))
        region.accepted_mode = request.mode
        region.accepted_stage = request.stage
        region.pending = ""
        region.failure = None

    # --- transitions -----------------------------------------------------------------------

    def _record(self, region: Region, request: Request, result: str) -> None:
        if request.stage == INITIAL and not region.initial:
            region.initial = result.split(":", 1)[0]
        region.stages.append(
            {
                "stage": request.stage,
                "provider": request.model[0],
                "model": request.model[1],
                "context": request.mode,
                "result": result,
            }
        )

    def _decline(self, region: Region, request: Request) -> None:
        region.failure = "refused"
        if request.mode == FULL:
            region.declined_by = request.model
            region.declined_in_context = True
            region.pending = "decline"
        else:
            # A bare decline is final; the ladder does not restart.
            region.pending = ""

    def _format(self, region: Region, request: Request, *, unusable: bool = False) -> None:
        if region.failure is None:
            region.failure = "rejected"
        region.pending = "unusable" if unusable else "format"
        region.pending_model = request.model
        region.pending_mode = request.mode

    # --- the run ---------------------------------------------------------------------------

    def run(self) -> dict[str, Region]:
        primary = (self.s.provider, self.s.primary)
        if self.s.initial_mode == BARE:
            # A bare first request spends the region's one automatic bare request: a decline on it
            # is final, and a format failure has no bare retry left.
            for region in self.regions.values():
                region.bare_spent = True
            self._run([Request(primary, BARE, INITIAL, [r]) for chunk in self.chunks for r in chunk])
        else:
            self._run([Request(primary, FULL, INITIAL, chunk) for chunk in self.chunks if chunk])
        failover = [r for r in self.regions.values() if r.pending == "failover"]
        target = self.s.credential_failover() if failover and self.s.credential_failover else None
        for region in failover:
            region.pending = ""
            if target is None:
                region.failure = "unavailable"
        if target is not None:
            logger.warning(f"{self.prefix}Primary credential unusable; failing over to {target[0]}/{target[1]}")
            self._run(
                [
                    Request(target, FULL, CREDENTIAL_FAILOVER, failover[i : i + self.s.max_batch_size])
                    for i in range(0, len(failover), self.s.max_batch_size)
                ]
            )
        # Each round only moves regions forward; the bounds above (one alternate, one bare, each
        # ordinary alternate once) end it. The cap is a guard, not a budget.
        for _ in range(2 + len(self.s.ordinary) * 2 + 4):
            requests = self._next_actions()
            if not requests:
                break
            self._run(requests)
        for region in self.regions.values():
            if region.accepted is None and region.failure is None:
                region.failure = "unavailable"
        return self.regions

    # --- metrics ---------------------------------------------------------------------------

    def metrics(self) -> dict:
        """The refusal-run record: initial declines, dispatches by stage, recovery outcomes, and
        what each stage cost (stored whole by the backend as the run's ``recovery``).

        A region recovered on a bare alternate counts once. Attribution is by the stage that
        produced the accepted, validated answer.
        """
        recoveries = dict.fromkeys(RECOVERY_OUTCOMES, 0)
        not_recovered_causes: dict[str, int] = {}
        initial_declines = 0
        per_region = []
        for region in self.regions.values():
            initially_declined = region.initial == "declined"
            if initially_declined:
                initial_declines += 1
                if region.accepted is None:
                    recoveries["not_recovered"] += 1
                    cause = region.failure or "unavailable"
                    not_recovered_causes[cause] = not_recovered_causes.get(cause, 0) + 1
                elif region.accepted_stage == ALTERNATE_CONTEXT:
                    recoveries["alternate_context"] += 1
                elif region.accepted_stage == ALTERNATE_BARE:
                    recoveries["same_alternate_bare"] += 1
                elif region.accepted_stage == ORIGINAL_BARE:
                    recoveries["original_bare"] += 1
                else:
                    recoveries["other_recovery"] += 1
            per_region.append(
                {
                    "regionId": region.rid,
                    "initial": region.initial or "none",
                    "final": "translated" if region.accepted is not None else (region.failure or "unavailable"),
                    "stage": region.accepted_stage or (region.stages[-1]["stage"] if region.stages else ""),
                    "answeredBy": "/".join(region.answered_by) if region.answered_by else None,
                    "context": region.accepted_mode or None,
                    "attempts": [dict(s) for s in region.stages],
                }
            )
        with self.ledger.lock:
            spend = {
                stage: {"calls": entry["calls"], "usd": round(entry["usd"], 8), "unpriced": entry["unpriced"]}
                for stage, entry in self.ledger.spend.items()
            }
            # Refusal and format recovery only: a credential failover re-sends the first pass on
            # another key, which says nothing about what refusals cost.
            recovery = [entry for stage, entry in spend.items() if stage not in (INITIAL, CREDENTIAL_FAILOVER)]
            return {
                "initialDeclines": initial_declines,
                "batchDeclines": len(self.ledger.batch_declines),
                "batchBlocks": len(self.ledger.batch_blocks),
                "dispatches": dict(self.ledger.dispatches),
                "skippedRungs": dict(self.ledger.skipped),
                "recoveries": recoveries,
                "notRecoveredCauses": not_recovered_causes,
                # Spend by stage. recoverySpendUsd sums the refusal and format recovery stages (not
                # the first pass, not a credential failover). "unpriced" counts dispatched calls
                # that may have been billed but whose cost is not known here.
                "spendByStage": spend,
                "recoverySpendUsd": round(sum(entry["usd"] for entry in recovery), 8),
                "recoveryUnpricedCalls": sum(entry["unpriced"] for entry in recovery),
                "regions": per_region,
            }


def _parse_items(reply) -> list[dict] | None:
    """The reply's item list, or None when it is not a translations object at all."""
    if isinstance(reply, dict):
        data = reply
    else:
        text = str(reply).strip()
        if text.startswith("```"):
            lines = text.splitlines()[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            data = json.loads(text)
        except ValueError:
            return None
    if isinstance(data, dict):
        items = data.get("translations", data.get("items"))
    elif isinstance(data, list):
        items = data
    else:
        return None
    if not isinstance(items, list):
        return None
    return [item for item in items if isinstance(item, dict)]


__all__ = [
    "ALTERNATE_BARE",
    "ALTERNATE_CONTEXT",
    "BARE",
    "CREDENTIAL_FAILOVER",
    "FORMAT_BARE",
    "FULL",
    "INITIAL",
    "ORDINARY_ALTERNATE",
    "ORIGINAL_BARE",
    "PRODUCED",
    "Ladder",
    "Region",
    "Settings",
    "eligible_alternate",
    "ordinary_alternates",
    "refusal_alternates",
]
