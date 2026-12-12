"""Capability-gated reasoning controls (refusal plan §6): the plan, the catalog, and the payload."""

import json
from unittest.mock import MagicMock, patch

import pytest

from worker.provider_config import ProviderConfigLoader
from worker.rq_tasks import StatusReply, process_job_rq
from worker.services.catalog_refresh import openrouter_entry, openrouter_reasoning
from worker.services.llm_client import DEFAULT_MAX_OUTPUT_TOKENS, REASONING_MAX_TOKENS, LLMClient
from worker.services.reasoning import (
    answer_budget,
    bind_effort,
    current_effort,
    offered_efforts,
    plan_reasoning,
    reset_effort,
)

FLOOR = 8192
LEGACY = 4096
THREE = {"mandatory": False, "supportedEfforts": ["high", "medium", "low", "none"]}
MANDATORY = {"mandatory": True, "supportedEfforts": ["high", "medium", "low"]}


def _plan(capability, effort, answer=500, cap=32000):
    return plan_reasoning(capability, effort, answer_tokens=answer, floor=FLOOR, legacy_budget=LEGACY, cap=cap)


# --- the plan ----------------------------------------------------------------------------------


def test_no_effort_keeps_todays_budget_whatever_the_model():
    for capability in (None, {}, THREE, MANDATORY):
        plan = _plan(capability, "")
        assert (plan.reasoning, plan.max_tokens) == ({"max_tokens": LEGACY}, FLOOR)


def test_an_unknown_model_is_not_given_an_effort():
    plan = _plan(None, "high")
    assert (plan.reasoning, plan.max_tokens, plan.note) == ({"max_tokens": LEGACY}, FLOOR, "unknown_capability")


def test_a_model_that_does_not_reason_gets_no_reasoning_field():
    assert _plan({}, "high").reasoning is None


def test_a_supported_effort_is_sent_with_room_for_the_answer():
    plan = _plan(THREE, "high", answer=1600)
    assert plan.reasoning == {"effort": "high"}
    # 1600 visible tokens at 80% reasoning needs 8000; the floor is higher.
    assert plan.max_tokens == FLOOR
    plan = _plan({"mandatory": False}, "max", answer=1600)
    assert (plan.reasoning, plan.max_tokens) == ({"effort": "max"}, 32000)


def test_the_budget_is_capped_and_says_so():
    plan = _plan({"mandatory": False}, "max", answer=1600, cap=20000)
    assert plan.max_tokens == 20000
    assert "budget_capped" in plan.note


@pytest.mark.parametrize(
    ("capability", "asked", "sent"),
    [
        (THREE, "xhigh", "high"),  # nearest supported at or below
        (THREE, "minimal", "none"),
        (MANDATORY, "none", "low"),  # off is never sent to a model that must reason
        ({"mandatory": False, "supportedEfforts": ["high"]}, "low", "high"),  # nothing below: the lowest
    ],
)
def test_an_unsupported_effort_moves_to_one_the_model_takes(capability, asked, sent):
    plan = _plan(capability, asked)
    assert plan.reasoning == {"effort": sent}
    assert plan.note.startswith(f"effort_adjusted:{asked}->{sent}")


def test_off_is_sent_where_it_is_legal():
    plan = _plan(THREE, "none")
    assert (plan.reasoning, plan.max_tokens) == ({"effort": "none"}, FLOOR)


def test_offered_efforts_follow_the_capability():
    assert offered_efforts(None) == []
    assert offered_efforts({}) == []
    assert offered_efforts(THREE) == ["high", "medium", "low", "none"]
    assert offered_efforts(MANDATORY) == ["high", "medium", "low"]
    assert offered_efforts({"mandatory": True})[0] == "max" and "none" not in offered_efforts({"mandatory": True})


# --- the catalog -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            {
                "reasoning": {
                    "mandatory": True,
                    "supported_efforts": ["high", "low"],
                    "supports_max_tokens": True,
                    "default_effort": "low",
                },
                "supported_parameters": ["reasoning"],
            },
            {"mandatory": True, "supportedEfforts": ["high", "low"], "supportsMaxTokens": True, "defaultEffort": "low"},
        ),
        ({"supported_parameters": ["reasoning", "max_tokens"]}, {"mandatory": False}),
        ({"supported_parameters": ["max_tokens"]}, {}),
        ({}, None),
    ],
)
def test_the_refresh_copies_reasoning_metadata(model, expected):
    assert openrouter_reasoning(model) == expected
    entry = openrouter_entry({"id": "m", "pricing": {}, **model}, managed=False)
    assert entry.get("reasoning") == expected


def test_the_loader_reads_and_publishes_the_capability(tmp_path):
    path = tmp_path / "providers.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "openrouter": {
                        "models": {
                            "tl": [
                                {"id": "r/model", "reasoning": THREE},
                                {"id": "plain/model", "reasoning": {}},
                                {"id": "old/model"},
                            ]
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loader = ProviderConfigLoader(str(path))
    assert loader.reasoning_capability("openrouter", "r/model") == THREE
    assert loader.reasoning_capability("openrouter", "plain/model") == {}
    assert loader.reasoning_capability("openrouter", "old/model") is None
    assert loader.reasoning_capability("openrouter", "missing") is None
    redis = MagicMock()
    loader.publish_config_to_redis(redis)
    published = json.loads(redis.set.call_args.args[1])["providers"]["openrouter"]["models"]["tl"]
    assert [m.get("reasoning") for m in published] == [THREE, {}, None]


# --- the outgoing payload ----------------------------------------------------------------------


def _payload(capability, effort, answer=None):
    loader = MagicMock()
    loader.reload_if_changed.return_value = False
    loader.reasoning_capability.return_value = capability
    token = bind_effort(effort)
    try:
        with patch("worker.services.llm_client.get_config_loader", return_value=loader):
            client = LLMClient("openrouter", "key", "r/model")
            if answer is None:
                return client._build_payload([{"role": "user", "content": "x"}], response_schema={"type": "object"})
            with answer_budget(answer):
                return client._build_payload([{"role": "user", "content": "x"}], response_schema={"type": "object"})
    finally:
        reset_effort(token)


def test_the_payload_is_unchanged_without_an_effort():
    payload = _payload(THREE, "")
    assert payload["reasoning"] == {"max_tokens": REASONING_MAX_TOKENS}
    assert payload["max_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS


def test_the_payload_carries_the_chosen_effort_and_never_both_fields():
    payload = _payload(MANDATORY, "none")
    assert payload["reasoning"] == {"effort": "low"}
    payload = _payload({"mandatory": False}, "max", answer=1600)
    assert payload["reasoning"] == {"effort": "max"}
    assert payload["max_tokens"] == 32000


def test_a_non_reasoning_model_gets_no_reasoning_field():
    assert "reasoning" not in _payload({}, "high")


# --- binding per stage -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("queue", "handler", "expected"),
    [
        ("queue:translation", "process_translation", "high"),
        ("queue:region-redo-tl", "process_region_redo", "high"),
        ("queue:qa", "process_qa", "low"),
        ("queue:ocr", "process_ocr", ""),
    ],
)
def test_each_stage_runs_with_its_own_effort(queue, handler, expected):
    seen = []
    pending = MagicMock(status_code=200)
    pending.json.return_value = {"status": "PENDING"}
    with (
        patch("worker.rq_tasks.check_stale_job", return_value=False),
        patch("worker.rq_tasks.requests.get", return_value=pending),
        patch("worker.rq_tasks.JobHeartbeat"),
        patch("worker.rq_tasks.update_job_status", return_value=StatusReply(True)),
        patch(f"worker.rq_tasks.{handler}", side_effect=lambda _job: seen.append(current_effort())),
    ):
        process_job_rq(queue, {"jobId": "j", "imageId": "i", "tlReasoningEffort": "high", "qaReasoningEffort": "low"})
    assert seen == [expected]
    assert current_effort() == "", "the binding ends with the job"
