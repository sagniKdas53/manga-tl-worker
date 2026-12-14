"""The refusal ladder (refusal plan, sections 1 and 3), driven by a scripted model.

Four invented regions. The initial contextual request to primary P translates A and D, declines B
with a structured refusal and C with a prose one. Each case scripts what the alternate F -- or P
itself, when no alternate is eligible -- answers next, and asserts the outbound requests in order:
model, context mode, and which regions were asked for. Source texts are made-up filler.
"""

import json
from unittest.mock import patch

import pytest

from worker.services.call_outcome import DECLINED, OPERATIONAL, PROVIDER_BLOCKED, UNUSABLE, CallOutcome
from worker.services.llm_client import LLMResponse
from worker.services.translation_recovery import (
    ALTERNATE_BARE,
    ALTERNATE_CONTEXT,
    CREDENTIAL_FAILOVER,
    FORMAT_BARE,
    INITIAL,
    ORDINARY_ALTERNATE,
    Ladder,
    Settings,
    ordinary_alternates,
    refusal_alternates,
)

SOURCES = {"A": "あいうえお", "B": "かきくけこ", "C": "さしすせそ", "D": "たちつてと"}
REGIONS = [{"id": rid, "text": text} for rid, text in SOURCES.items()]

# Item-level behaviours a script can give a region.
OK = "ok"
STRUCTURED = "structured"  # refused: true, with a reason when reasons are on
PROSE = "prose"  # a decline written as the translation
MISSING = "missing"  # left out of the reply
ECHO = "echo"  # the source handed back, which validation rejects
# Whole-request behaviours.
WHOLE_DECLINE = "whole_decline"
BLOCK = "block"
TIMEOUT = "timeout"
LOST = "lost"  # sent, reply lost: it may have been charged
TRUNCATED = "truncated"

PROSE_DECLINE = "I'm sorry, but I can't translate this content."


@pytest.fixture(autouse=True)
def _nothing_parked():
    with patch("worker.services.translation_recovery.is_provider_auth_parked", return_value=False):
        yield


class Script:
    """A scripted provider. ``plan[(model, mode)]`` is a dict of region -> behaviour, a list of
    them consumed in order (one per request), or a whole-request behaviour string."""

    def __init__(self, plan, *, reasons=True, costs=None):
        self.plan = {key: (list(v) if isinstance(v, list) else v) for key, v in plan.items()}
        self.reasons = reasons
        # model -> what one of its calls cost, as LLMResponse.cost reports it. Unlisted: unpriced.
        self.costs = costs or {}
        self.calls: list[tuple[str, str, tuple[str, ...]]] = []

    def _behaviour(self, model, mode):
        entry = self.plan.get((model, mode))
        if isinstance(entry, list):
            if not entry:
                raise AssertionError(f"unscripted extra request to {model} ({mode})")
            return entry.pop(0)
        if entry is None:
            raise AssertionError(f"unscripted request to {model} ({mode})")
        return entry

    def _reply(self, model, mode, ids, outcome):
        self.calls.append((model, mode, tuple(ids)))
        behaviour = self._behaviour(model, mode)
        if isinstance(behaviour, str):
            kind, cause = {
                WHOLE_DECLINE: (DECLINED, "provider_stop_reason"),
                BLOCK: (PROVIDER_BLOCKED, "PROHIBITED_CONTENT"),
                TIMEOUT: (OPERATIONAL, "deadline"),
                LOST: (OPERATIONAL, "delivery_uncertain"),
                TRUNCATED: (UNUSABLE, "truncated"),
            }[behaviour]
            # A 200 that declined or was cut short carries a reply (and its cost); an HTTP block, a
            # timeout and a lost reply carry none.
            replied = behaviour in (WHOLE_DECLINE, TRUNCATED)
            response = self._response(model) if replied else None
            outcome["call"] = CallOutcome(kind, cause=cause, model=model, dispatched=True, response=response)
            return None
        items = []
        for rid in ids:
            what = behaviour.get(rid, OK)
            if what == MISSING:
                continue
            item = {"id": rid, "translation": f"Line {rid} from {model}, {mode}."}
            if what == STRUCTURED:
                item = {"id": rid, "translation": "", "refused": True}
                if self.reasons:
                    item["refusalReason"] = "fixture decline"
            elif what == PROSE:
                item["translation"] = PROSE_DECLINE
            elif what == ECHO:
                item["translation"] = SOURCES[rid]
            items.append(item)
        outcome["call"] = CallOutcome("produced", model=model, dispatched=True, response=self._response(model))
        outcome["answeredBy"] = ("openrouter", model)
        return json.dumps({"translations": items})

    def _response(self, model):
        return LLMResponse(content="", model=model, provider="openrouter", cost=self.costs.get(model))

    def batch(self, regions, model, outcome):
        return self._reply(model[1], "full", [r["id"] for r in regions], outcome)

    def bare(self, region, model, outcome):
        return self._reply(model[1], "bare", [region["id"]], outcome)


def _ladder(script, *, alternates=("F",), ordinary=(), fallbacks=True, chunks=None, failover=None):
    settings = Settings(
        provider="openrouter",
        primary="P",
        use_fallback_models=fallbacks,
        refusal_alternates=list(alternates),
        ordinary=list(ordinary),
        credential_failover=failover,
        response_schema={},
        context_str="",
        source_lang="ja",
        target_lang="en",
        routing_strategy=None,
        max_batch_size=10,
        request_id="test",
        concurrency=1,
    )
    return Ladder(settings, REGIONS, chunks or [REGIONS], call_batch=script.batch, call_bare=script.bare)


INITIAL_PAGE = {"B": STRUCTURED, "C": PROSE}


def _bare_calls(script):
    return sorted(c for c in script.calls if c[1] == "bare")


# --- the four section 1 traces ----------------------------------------------------------------


@pytest.mark.parametrize("reasons", [True, False])
def test_alternate_answers_both_in_context(reasons):
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): {}}, reasons=reasons)
    ladder = _ladder(script)
    regions = ladder.run()

    assert script.calls == [("P", "full", ("A", "B", "C", "D")), ("F", "full", ("B", "C"))]
    assert all(r.accepted is not None for r in regions.values())
    assert regions["B"].answered_by == ("openrouter", "F") and regions["B"].accepted_mode == "full"
    metrics = ladder.metrics()
    assert metrics["initialDeclines"] == 2
    assert metrics["recoveries"]["alternate_context"] == 2
    assert metrics["dispatches"] == {INITIAL: 1, ALTERNATE_CONTEXT: 1}


def test_spend_is_recorded_by_stage_and_recovery_is_summed_apart():
    script = Script(
        {("P", "full"): INITIAL_PAGE, ("F", "full"): {"C": STRUCTURED}, ("F", "bare"): [{}]},
        costs={"P": 0.002, "F": 0.0005},
    )
    ladder = _ladder(script)
    ladder.run()
    metrics = ladder.metrics()
    assert metrics["spendByStage"] == {
        INITIAL: {"calls": 1, "usd": 0.002, "unpriced": 0},
        ALTERNATE_CONTEXT: {"calls": 1, "usd": 0.0005, "unpriced": 0},
        ALTERNATE_BARE: {"calls": 1, "usd": 0.0005, "unpriced": 0},
    }
    assert metrics["recoverySpendUsd"] == 0.001, "the first pass is not recovery"
    assert metrics["recoveryUnpricedCalls"] == 0


def test_a_call_with_no_known_cost_is_unpriced_not_free():
    # F's reply is lost in flight: it may have been billed, so it is counted, without a price.
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): LOST}, costs={"P": 0.002, "F": 0.0005})
    ladder = _ladder(script)
    ladder.run()
    metrics = ladder.metrics()
    assert metrics["spendByStage"][ALTERNATE_CONTEXT] == {"calls": 1, "usd": 0.0, "unpriced": 1}
    assert metrics["recoverySpendUsd"] == 0.0 and metrics["recoveryUnpricedCalls"] == 1


def test_an_http_rejection_costs_nothing_and_is_not_unpriced():
    # F's request is blocked over HTTP: nothing was generated, so nothing was billed.
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): BLOCK}, costs={"P": 0.002, "F": 0.0005})
    ladder = _ladder(script)
    ladder.run()
    metrics = ladder.metrics()
    assert metrics["spendByStage"][ALTERNATE_CONTEXT] == {"calls": 1, "usd": 0.0, "unpriced": 0}
    assert metrics["recoveryUnpricedCalls"] == 0


def test_a_reply_without_a_cost_is_unpriced():
    # F answered, but its provider reported no cost (and none could be estimated).
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): {}}, costs={"P": 0.002})
    ladder = _ladder(script)
    ladder.run()
    metrics = ladder.metrics()
    assert metrics["spendByStage"][ALTERNATE_CONTEXT] == {"calls": 1, "usd": 0.0, "unpriced": 1}
    assert metrics["recoveryUnpricedCalls"] == 1


def test_a_credential_failover_is_not_recovery_spend():
    script = Script({}, costs={"G": 0.003})

    def reply(model, mode, ids, outcome):
        script.calls.append((model, mode, tuple(ids)))
        if model == "P":
            outcome["call"] = CallOutcome(OPERATIONAL, cause="auth_rejected", model=model, dispatched=True)
            return None
        outcome["call"] = CallOutcome("produced", model=model, dispatched=True, response=script._response(model))
        outcome["answeredBy"] = ("gemini", model)
        return json.dumps({"translations": [{"id": rid, "translation": f"Line {rid}."} for rid in ids]})

    script._reply = reply
    ladder = _ladder(script, failover=lambda: ("gemini", "G"))
    ladder.run()
    metrics = ladder.metrics()
    assert metrics["spendByStage"] == {
        INITIAL: {"calls": 1, "usd": 0.0, "unpriced": 0},
        CREDENTIAL_FAILOVER: {"calls": 1, "usd": 0.003, "unpriced": 0},
    }
    assert metrics["recoverySpendUsd"] == 0.0, "a failover re-sends the first pass; it is not refusal recovery"


def test_a_clean_page_has_no_recovery_spend():
    script = Script({("P", "full"): {}}, costs={"P": 0.002})
    ladder = _ladder(script)
    ladder.run()
    metrics = ladder.metrics()
    assert metrics["spendByStage"] == {INITIAL: {"calls": 1, "usd": 0.002, "unpriced": 0}}
    assert metrics["recoverySpendUsd"] == 0.0 and metrics["recoveryUnpricedCalls"] == 0


@pytest.mark.parametrize("reasons", [True, False])
def test_alternate_answers_b_and_declines_c_then_answers_c_bare(reasons):
    script = Script(
        {("P", "full"): INITIAL_PAGE, ("F", "full"): {"C": STRUCTURED}, ("F", "bare"): [{}]}, reasons=reasons
    )
    ladder = _ladder(script)
    regions = ladder.run()

    assert script.calls == [
        ("P", "full", ("A", "B", "C", "D")),
        ("F", "full", ("B", "C")),
        ("F", "bare", ("C",)),
    ]
    assert regions["C"].accepted is not None and regions["C"].accepted_stage == ALTERNATE_BARE
    recoveries = ladder.metrics()["recoveries"]
    assert recoveries["alternate_context"] == 1
    assert recoveries["same_alternate_bare"] == 1, "recovered on a bare alternate counts once"
    assert sum(recoveries.values()) == 2


def test_alternate_declines_c_bare_too_leaves_one_open_decline():
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): {"C": PROSE}, ("F", "bare"): [{"C": PROSE}]})
    ladder = _ladder(script)
    regions = ladder.run()

    assert len(script.calls) == 3
    assert regions["B"].accepted is not None
    assert regions["C"].accepted is None and regions["C"].failure == "refused"
    metrics = ladder.metrics()
    assert metrics["recoveries"]["alternate_context"] == 1
    assert metrics["recoveries"]["not_recovered"] == 1
    assert metrics["notRecoveredCauses"] == {"refused": 1}


@pytest.mark.parametrize("reasons", [True, False])
def test_alternate_declines_both_and_the_ladder_does_not_restart(reasons):
    script = Script(
        {
            ("P", "full"): INITIAL_PAGE,
            ("F", "full"): {"B": STRUCTURED, "C": PROSE},
            ("F", "bare"): [{"B": STRUCTURED}, {"C": PROSE}],
        },
        reasons=reasons,
    )
    ladder = _ladder(script, alternates=("F", "G"))
    regions = ladder.run()

    assert script.calls[:2] == [("P", "full", ("A", "B", "C", "D")), ("F", "full", ("B", "C"))]
    assert _bare_calls(script) == [("F", "bare", ("B",)), ("F", "bare", ("C",))]
    assert len(script.calls) == 4, "never a second alternate, never P bare"
    assert {rid: r.failure for rid, r in regions.items() if r.accepted is None} == {"B": "refused", "C": "refused"}
    if reasons:
        assert regions["B"].stated_reason == "fixture decline"
    assert ladder.metrics()["recoveries"]["not_recovered"] == 2


@pytest.mark.parametrize(
    "setup",
    [
        {"fallbacks": False},
        {"alternates": ()},
        {"alternates": ("P",)},  # the only listed alternate is the decliner itself
    ],
    ids=["fallbacks-off", "no-alternates", "no-distinct-alternate"],
)
def test_without_an_eligible_alternate_the_decliner_is_asked_bare(setup):
    script = Script({("P", "full"): INITIAL_PAGE, ("P", "bare"): [{}, {"C": PROSE}]})
    ladder = _ladder(script, **setup)
    regions = ladder.run()

    assert script.calls[0] == ("P", "full", ("A", "B", "C", "D"))
    assert _bare_calls(script) == [("P", "bare", ("B",)), ("P", "bare", ("C",))]
    assert len(script.calls) == 3
    # The bare order is either; B's bare answer is the first scripted one only if B went first.
    settled = {rid: (r.accepted is not None, r.failure) for rid, r in regions.items()}
    assert sorted(v for k, v in settled.items() if k in "BC") == [(False, "refused"), (True, None)]
    metrics = ladder.metrics()
    assert metrics["initialDeclines"] == 2
    assert metrics["recoveries"]["original_bare"] == 1
    assert metrics["recoveries"]["not_recovered"] == 1
    assert ALTERNATE_CONTEXT not in metrics["dispatches"]


def test_a_parked_provider_has_no_eligible_alternate():
    script = Script({("P", "full"): INITIAL_PAGE, ("P", "bare"): [{}, {}]})
    with patch("worker.services.translation_recovery.is_provider_auth_parked", return_value=True):
        _ladder(script).run()
    assert {c[0] for c in script.calls} == {"P"}


def test_an_alternate_behind_a_parked_pin_is_skipped():
    from worker.services.translation_recovery import eligible_alternate

    def parked(provider, model=None):
        return model == "pinned/parked"

    with patch("worker.services.translation_recovery.is_provider_auth_parked", side_effect=parked):
        alternates = ["pinned/parked", "healthy/model"]
        assert eligible_alternate("openrouter", "declined/model", alternates, True) == (
            "openrouter",
            "healthy/model",
        )
        assert eligible_alternate("openrouter", "declined/model", ["pinned/parked"], True) is None


# --- blocks, unreadables, operational ----------------------------------------------------------


def test_a_whole_request_block_stops_every_region_it_carried():
    script = Script({("P", "full"): BLOCK})
    ladder = _ladder(script, ordinary=("M2",))
    regions = ladder.run()
    assert script.calls == [("P", "full", ("A", "B", "C", "D"))]
    assert {r.failure for r in regions.values()} == {"provider_blocked"}
    metrics = ladder.metrics()
    assert metrics["batchBlocks"] == 1
    assert metrics["initialDeclines"] == 0, "a block is not a decline of every region"


def test_a_block_on_the_alternate_rung_stops_there():
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): BLOCK})
    regions = _ladder(script).run()
    assert len(script.calls) == 2
    assert regions["B"].failure == regions["C"].failure == "provider_blocked"
    assert regions["A"].accepted is not None


def test_a_whole_request_decline_is_one_observation_not_four():
    script = Script({("P", "full"): WHOLE_DECLINE, ("F", "full"): {}})
    ladder = _ladder(script)
    ladder.run()
    assert script.calls[1] == ("F", "full", ("A", "B", "C", "D"))
    metrics = ladder.metrics()
    assert metrics["batchDeclines"] == 1


def test_a_timeout_after_a_decline_keeps_the_decline():
    """An operational failure is not another decline and cannot erase the earlier one."""
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): TIMEOUT, ("F", "bare"): [TIMEOUT, TIMEOUT]})
    regions = _ladder(script).run()
    assert regions["B"].failure == regions["C"].failure == "refused"


def test_a_timeout_on_the_initial_request_is_unavailable_and_nothing_else_is_asked():
    script = Script({("P", "full"): TIMEOUT})
    regions = _ladder(script, ordinary=("M2",)).run()
    assert len(script.calls) == 1
    assert {r.failure for r in regions.values()} == {"unavailable"}


def test_a_lost_reply_is_not_sent_again_and_is_not_unavailable():
    """Refusal plan section 3: after ambiguous delivery, surface the uncertainty, never re-send.

    "unavailable" is what the handler re-queues, so a lost reply must not become it.
    """
    script = Script({("P", "full"): LOST})
    regions = _ladder(script, ordinary=("M2",)).run()
    assert len(script.calls) == 1
    assert {r.failure for r in regions.values()} == {"delivery_uncertain"}


def test_a_lost_reply_on_the_alternate_keeps_the_decline():
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): LOST})
    regions = _ladder(script).run()
    assert regions["B"].failure == regions["C"].failure == "refused"
    # Nothing more is asked after F's reply was lost: F may have answered, and been paid.
    assert script.calls == [("P", "full", ("A", "B", "C", "D")), ("F", "full", ("B", "C"))]


def test_a_rejected_credential_fails_over_once():
    script = Script({})

    def reply(model, mode, ids, outcome):
        script.calls.append((model, mode, tuple(ids)))
        if model == "P":
            outcome["call"] = CallOutcome(OPERATIONAL, cause="auth_rejected", model=model, dispatched=True)
            return None
        outcome["call"] = CallOutcome("produced", model=model, dispatched=True)
        outcome["answeredBy"] = ("gemini", model)
        return json.dumps({"translations": [{"id": rid, "translation": f"Line {rid}."} for rid in ids]})

    script._reply = reply
    regions = _ladder(script, failover=lambda: ("gemini", "G")).run()
    assert [c[0] for c in script.calls] == ["P", "G"]
    assert all(r.answered_by == ("gemini", "G") for r in regions.values())


# --- format recovery ---------------------------------------------------------------------------


def test_a_missing_item_goes_bare_on_the_same_model_then_to_ordinary_alternates():
    script = Script(
        {("P", "full"): {"B": MISSING}, ("P", "bare"): [{"B": ECHO}], ("M2", "full"): {}},
    )
    ladder = _ladder(script, ordinary=("M2",))
    regions = ladder.run()
    assert script.calls == [
        ("P", "full", ("A", "B", "C", "D")),
        ("P", "bare", ("B",)),
        ("M2", "full", ("B",)),
    ]
    assert regions["B"].answered_by == ("openrouter", "M2")
    assert regions["B"].accepted_stage == ORDINARY_ALTERNATE
    assert ladder.metrics()["dispatches"][FORMAT_BARE] == 1


def test_valid_siblings_are_kept_when_one_item_fails():
    script = Script({("P", "full"): {"B": ECHO}, ("P", "bare"): [{"B": ECHO}]})
    regions = _ladder(script).run()
    assert [rid for rid, r in regions.items() if r.accepted is not None] == ["A", "C", "D"]
    assert regions["B"].failure == "rejected"
    assert all(c[2] in (("A", "B", "C", "D"), ("B",)) for c in script.calls), "A/C/D never asked again"


def test_an_unusable_whole_reply_skips_the_bare_retry():
    script = Script({("P", "full"): TRUNCATED, ("M2", "full"): {}})
    regions = _ladder(script, ordinary=("M2",)).run()
    assert script.calls == [("P", "full", ("A", "B", "C", "D")), ("M2", "full", ("A", "B", "C", "D"))]
    assert all(r.accepted is not None for r in regions.values())


def test_each_ordinary_alternate_is_asked_once_with_fallbacks_on_only():
    script = Script({("P", "full"): TRUNCATED, ("M2", "full"): TRUNCATED, ("M3", "full"): TRUNCATED})
    regions = _ladder(script, ordinary=("M2", "M3")).run()
    assert [c[0] for c in script.calls] == ["P", "M2", "M3"]
    assert {r.failure for r in regions.values()} == {"rejected"}

    script = Script({("P", "full"): TRUNCATED})
    _ladder(script, ordinary=("M2", "M3"), fallbacks=False).run()
    assert [c[0] for c in script.calls] == ["P"]


def test_a_declined_region_never_reaches_an_ordinary_alternate():
    """The refusal list sets preference, not permission: an empty one is not filled from the
    ordinary model list."""
    script = Script({("P", "full"): INITIAL_PAGE, ("P", "bare"): [TRUNCATED, TRUNCATED]})
    regions = _ladder(script, alternates=(), ordinary=("M2",)).run()
    assert "M2" not in {c[0] for c in script.calls}
    assert regions["B"].failure == regions["C"].failure == "refused"


def test_nothing_is_asked_twice_in_the_same_mode_and_stage():
    script = Script({("P", "full"): INITIAL_PAGE, ("F", "full"): INITIAL_PAGE, ("F", "bare"): [{}, {}]})
    _ladder(script).run()
    keys = [(c[0], c[1], rid) for c in script.calls for rid in c[2]]
    assert len(keys) == len(set(keys))


# --- the job's lists ---------------------------------------------------------------------------


def test_the_jobs_refusal_list_wins_even_when_saved_empty(monkeypatch):
    monkeypatch.setenv("TL_REFUSAL_FALLBACK_MODELS", "env-a,env-b")
    assert refusal_alternates({"tlRefusalFallbackModels": []}) == []
    assert refusal_alternates({"tlRefusalFallbackModels": ["x", " x ", "", "y"]}) == ["x", "y"]
    assert refusal_alternates({}) == ["env-a", "env-b"], "only a legacy job reads the environment"


def test_ordinary_alternates_skip_the_primary_and_end_with_a_same_provider_fallback():
    job = {"tlModelList": ["P", "M2", "M2", "M3"]}
    assert ordinary_alternates(job, "openrouter", "P", ("openrouter", "key", "M4")) == ["M2", "M3", "M4"]
    assert ordinary_alternates(job, "openrouter", "P", ("gemini", "key", "G")) == ["M2", "M3"]


# --- review follow-ups --------------------------------------------------------------------------


def test_a_request_that_raises_fails_alone_and_its_siblings_still_settle():
    """A 200 whose body is not JSON makes the client raise. That is one request's operational
    failure, not the page's: the sibling chunk's answer is still applied."""
    script = Script({("P", "full"): {}})
    ordinary_batch = script.batch

    def batch(regions, model, outcome):
        if regions[0]["id"] == "A":
            script.calls.append((model[1], "full", tuple(r["id"] for r in regions)))
            raise ValueError("not json")
        return ordinary_batch(regions, model, outcome)

    script.batch = batch
    chunks = [REGIONS[:2], REGIONS[2:]]
    regions = _ladder(script, chunks=chunks).run()
    assert {rid for rid, r in regions.items() if r.accepted is not None} == {"C", "D"}
    assert regions["A"].failure == regions["B"].failure == "unavailable"


def test_a_legacy_list_is_only_used_for_the_workers_own_provider():
    with patch("worker.config.TL_CONFIG") as tl:
        tl.provider = "openrouter"
        tl.llm_model_list = ["vendor/model-x"]
        assert ordinary_alternates({}, "gemini", "gemini-pro", None) == []
        assert ordinary_alternates({}, "openrouter", "P", None) == ["vendor/model-x"]


@pytest.mark.parametrize("bare", [False, True])
def test_a_local_alternate_is_actually_the_model_asked(bare):
    """With Ollama or LM Studio the selected model must reach the runtime; the runtime's default
    would re-ask the model that declined while the answer was credited to the alternate."""
    from worker.services import translation

    reply = json.dumps({"translations": [{"id": "A", "translation": "Line A."}]})
    with patch.object(translation, "try_local_ai", return_value=reply) as local:
        outcome: dict = {}
        if bare:
            translation.translate_bare("A", "あいうえお", provider="ollama", model="local-alt", outcome=outcome)
        else:
            translation.translate_batch_llm(
                [{"id": "A", "text": "あいうえお"}], provider="ollama", llm_model="local-alt", last_outcome=outcome
            )
    assert local.call_args.kwargs["model"] == "local-alt"
    assert outcome["answeredBy"] == ("ollama", "local-alt")
