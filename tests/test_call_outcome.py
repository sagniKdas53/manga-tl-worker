"""One typed result per outbound call, classified before anything parses the content.

Refusal plan section 3 ("classify first") and section 5.1 ("classify before parking"). Each test
here fails on the code before this change: a truncated reply came back as content, a marked 403
parked the provider for every job, and the error log carried the provider's raw body.
"""

import json
import logging
from unittest.mock import MagicMock, patch

import pytest
import requests

from worker.services import llm_client, provider_pins
from worker.services.call_outcome import (
    DECLINED,
    OPERATIONAL,
    PRODUCED,
    PROVIDER_BLOCKED,
    UNREADABLE,
    UNUSABLE,
    error_message,
    error_type,
    is_refusal_error,
    looks_degenerate,
    policy_code,
)
from worker.services.llm_client import LLMClient
from worker.services.translation import try_cloud_ai, try_cloud_ai_vision, try_cloud_ai_vision_batch
from worker.services.translation_recovery import eligible_alternate

SCHEMA = {"type": "object", "properties": {"translations": {"type": "array"}}, "required": ["translations"]}
SENTINEL = "zxq-sentinel-7731"


@pytest.fixture(autouse=True)
def _clean_provider_state():
    for registry in (
        llm_client.PROVIDER_AUTH_FAILURES,
        llm_client.PROVIDER_COOLDOWNS,
        llm_client.PROVIDER_CONSECUTIVE_429S,
    ):
        registry.clear()
    yield
    for registry in (
        llm_client.PROVIDER_AUTH_FAILURES,
        llm_client.PROVIDER_COOLDOWNS,
        llm_client.PROVIDER_CONSECUTIVE_429S,
    ):
        registry.clear()


@pytest.fixture
def no_retry_sleep():
    with patch("tenacity.nap.time.sleep"), patch("worker.services.llm_client.wait_for_cooldown"):
        yield


def _openai(content, finish="stop", **message):
    body = {
        "id": "gen-1",
        "model": "m-resolved",
        "choices": [{"message": {"content": content, **message}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
    }
    return MagicMock(status_code=200, json=MagicMock(return_value=body), text=json.dumps(body), headers={})


def _ok_body(body):
    """A 200 whose body is ``body`` as given, with the usage every classified reply carries."""
    body = {"id": "gen-1", "model": "m-resolved", **body}
    body.setdefault("usage", {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60})
    return MagicMock(status_code=200, json=MagicMock(return_value=body), text=json.dumps(body), headers={})


def _choice_error(error_type_value, content=""):
    """OpenRouter's non-streaming shape for an error after generation began: on the choice."""
    error = {"code": 502, "message": "Provider error", "metadata": {"error_type": error_type_value}}
    return _ok_body({"choices": [{"message": {"content": content}, "finish_reason": "error", "error": error}]})


def _top_error(error_type_value):
    """...and with no choices at all: only a top-level error beside the id."""
    return _ok_body({"error": {"code": 502, "message": "Provider error", "metadata": {"error_type": error_type_value}}})


def _error(status, body, headers=None):
    text = body if isinstance(body, str) else json.dumps(body)
    return MagicMock(status_code=status, text=text, headers=headers or {})


def _call(mock_post, response, provider="openrouter", schema=None):
    mock_post.return_value = response
    client = LLMClient(provider=provider, api_key="k", model="m")
    return client.call([{"role": "user", "content": "Hi"}], response_schema=schema)


MARKED_403 = {
    "error": {
        "code": 403,
        "message": "Provider returned error",
        "metadata": {"raw": json.dumps({"error": {"code": "PROHIBITED_CONTENT", "message": "blocked"}})},
    }
}


# --- policy codes ----------------------------------------------------------------------------


def test_policy_code_reads_structured_fields_only():
    assert policy_code(json.dumps(MARKED_403)) == "PROHIBITED_CONTENT"
    sse = '{"error":{"code":400,"metadata":{"raw":"data: {\\"error\\":{\\"code\\":\\"data_inspection_failed\\"}}"}}}'
    assert policy_code(sse) == "data_inspection_failed"
    assert policy_code('{"error":{"code":"content_policy_violation"}}') == "content_policy_violation"
    moderation = {"error": {"code": 403, "metadata": {"reasons": ["x"], "flagged_input": "..."}}}
    assert policy_code(json.dumps(moderation)) == "moderation_flagged"


# OpenRouter's normalised error shapes (openrouter.ai/docs/api-reference/errors): a typed
# error_type in metadata, beside a numeric code that matches the HTTP status.
REFUSAL_403 = {"error": {"code": 403, "message": "Provider returned error", "metadata": {"error_type": "refusal"}}}
FILTER_403 = {
    "error": {"code": 403, "message": "Provider returned error", "metadata": {"error_type": "content_policy_violation"}}
}
DENIED_403 = {"error": {"code": 403, "message": "Forbidden", "metadata": {"error_type": "permission_denied"}}}


def test_error_type_reads_openrouters_typed_code():
    assert error_type(json.dumps(REFUSAL_403)) == "refusal"
    assert error_type(REFUSAL_403["error"]) == "refusal", "an already parsed error object works too"
    # The Anthropic-shaped endpoint puts it beside the native type.
    assert error_type('{"error":{"type":"permission_error","error_type":"Refusal"}}') == "refusal"
    assert error_type('{"error":{"code":403,"message":"refusal"}}') == "", "never read from prose"
    assert error_type("Forbidden") == "" and error_type("") == "" and error_type(None) == ""
    assert is_refusal_error(json.dumps(REFUSAL_403))
    assert not is_refusal_error(json.dumps(FILTER_403))


def test_policy_code_reads_openrouters_error_type():
    assert policy_code(json.dumps(FILTER_403)) == "content_policy_violation"
    assert policy_code(json.dumps(REFUSAL_403)) == "", "a model's refusal is a decline, not a policy block"
    assert policy_code(json.dumps(DENIED_403)) == ""
    # The upstream provider's own code, passed through by OpenRouter.
    passthrough = {"error": {"code": 400, "metadata": {"error_type": "invalid_request", "provider_code": "SAFETY"}}}
    assert policy_code(json.dumps(passthrough)) == "SAFETY"


def test_error_message_is_the_stated_reason():
    assert error_message(json.dumps(REFUSAL_403)) == "Provider returned error"
    assert error_message('{"error":{"message":null}}') == "" and error_message("Forbidden") == ""


@pytest.mark.parametrize(
    "body",
    [
        '{"error":{"code":401,"message":"Invalid API key"}}',
        '{"error":{"code":403,"message":"This may violate our content policy"}}',
        '{"error":{"code":400,"message":"inappropriate content in prompt"}}',
        "Forbidden",
        "",
    ],
)
def test_words_in_a_message_are_not_a_policy_code(body):
    assert policy_code(body) == ""


# --- classification of HTTP errors -------------------------------------------------------------


@patch("worker.services.llm_client.requests.post")
def test_a_marked_403_is_a_block_and_does_not_park_the_provider(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(403, MARKED_403))
    assert outcome.kind == PROVIDER_BLOCKED and outcome.cause == "PROHIBITED_CONTENT"
    assert outcome.dispatched and outcome.status_code == 403
    assert mock_post.call_count == 1
    assert not llm_client.is_provider_auth_parked("openrouter"), "a block is about the request, not the key"
    # The next, clean request still goes out.
    assert _call(mock_post, _openai("Hello")).kind == PRODUCED


@patch("worker.services.llm_client.requests.post")
def test_a_refusal_403_is_a_decline_and_does_not_park_the_provider(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(403, REFUSAL_403), schema=SCHEMA)
    assert outcome.kind == DECLINED and outcome.cause == "provider_error_refusal"
    assert outcome.dispatched and outcome.status_code == 403
    assert mock_post.call_count == 1, "no retry and no schema step-down"
    assert not llm_client.is_provider_auth_parked("openrouter"), "a refusal is about the request, not the key"
    # The refusal ladder can still pick an alternate on the same provider ...
    assert eligible_alternate("openrouter", "m", ["m", "m2"], True) == ("openrouter", "m2")
    # ... and the next request still goes out.
    assert _call(mock_post, _openai("Hello")).kind == PRODUCED


@patch("worker.services.llm_client.requests.post")
def test_a_refusal_403_keeps_its_stated_reason(mock_post, no_retry_sleep):
    body = {"error": {"code": 403, "message": "fixture reason", "metadata": {"error_type": "refusal"}}}
    outcome = _call(mock_post, _error(403, body))
    assert outcome.kind == DECLINED and outcome.reason_text == "fixture reason"
    assert "fixture reason" not in repr(outcome), "the reason stays out of reprs and logs"


@patch("worker.services.llm_client.requests.post")
def test_a_refusal_403_on_a_pinned_model_parks_neither_the_pin_nor_the_provider(mock_post, no_retry_sleep, monkeypatch):
    monkeypatch.setenv(provider_pins.PINS_ENV, json.dumps({"m": "google-ai-studio"}))
    mock_post.return_value = _error(403, REFUSAL_403)
    client = LLMClient(provider="openrouter", api_key="k", model="m")
    assert client.pin == "google-ai-studio"
    outcome = client.call([{"role": "user", "content": "Hi"}])
    assert outcome.kind == DECLINED and outcome.cause == "provider_error_refusal"
    assert not llm_client.PROVIDER_AUTH_FAILURES, "neither the pin's key nor the provider is parked"


@patch("worker.services.llm_client.requests.post")
def test_a_403_carrying_both_a_refusal_and_a_policy_code_is_a_block(mock_post, no_retry_sleep):
    body = {
        "error": {
            "code": 403,
            "message": "Provider returned error",
            "metadata": {"error_type": "refusal", "raw": json.dumps({"error": {"code": "PROHIBITED_CONTENT"}})},
        }
    }
    outcome = _call(mock_post, _error(403, body))
    assert outcome.kind == PROVIDER_BLOCKED and outcome.cause == "PROHIBITED_CONTENT", "the block wins"
    assert not llm_client.is_provider_auth_parked("openrouter")


@patch("worker.services.llm_client.requests.post")
def test_a_refusal_403_reaches_the_ladder_as_a_refused_verdict(mock_post, no_retry_sleep):
    mock_post.return_value = _error(403, REFUSAL_403)
    outcome = {}
    assert try_cloud_ai("openrouter", "k", "m", "prompt", SCHEMA, outcome=outcome) is None
    assert outcome["verdict"].refused and outcome["verdict"].reason == "provider_error_refusal"


@patch("worker.services.llm_client.requests.post")
def test_a_content_filter_403_is_a_block_and_does_not_park_the_provider(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(403, FILTER_403))
    assert outcome.kind == PROVIDER_BLOCKED and outcome.cause == "content_policy_violation"
    assert mock_post.call_count == 1
    assert not llm_client.is_provider_auth_parked("openrouter")


@patch("worker.services.llm_client.requests.post")
def test_a_permission_denied_403_still_parks_the_provider(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(403, DENIED_403))
    assert outcome.kind == OPERATIONAL and outcome.cause == "auth_rejected"
    assert llm_client.is_provider_auth_parked("openrouter")


@patch("worker.services.llm_client.requests.post")
def test_a_policy_400_skips_the_schema_step_down(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(400, '{"error":{"code":"data_inspection_failed"}}'), schema=SCHEMA)
    assert outcome.kind == PROVIDER_BLOCKED
    assert mock_post.call_count == 1


@patch("worker.services.llm_client.requests.post")
def test_an_invalid_key_parks_and_the_next_call_is_not_dispatched(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(401, '{"error":{"message":"Invalid API key"}}'))
    assert outcome.kind == OPERATIONAL and outcome.cause == "auth_rejected" and outcome.dispatched
    assert llm_client.is_provider_auth_parked("openrouter")
    second = _call(mock_post, _openai("Hello"))
    assert second.kind == OPERATIONAL and second.cause == "auth_parked" and not second.dispatched
    assert mock_post.call_count == 1


@patch("worker.services.llm_client.requests.post")
def test_a_rate_limit_reports_its_retry_after(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(429, "{}", headers={"Retry-After": "30"}))
    assert outcome.kind == OPERATIONAL and outcome.cause == "rate_limited"
    assert outcome.retry_after is not None and 0 < outcome.retry_after <= 120


@patch("worker.services.llm_client.requests.post")
def test_a_connect_timeout_is_a_deadline(mock_post, no_retry_sleep):
    mock_post.side_effect = requests.exceptions.ConnectTimeout("slow")
    outcome = LLMClient(provider="openrouter", api_key="k", model="m").call([{"role": "user", "content": "Hi"}])
    assert outcome.kind == OPERATIONAL and outcome.cause == "deadline"


@patch("worker.services.llm_client.requests.post")
def test_a_read_timeout_is_an_uncertain_delivery(mock_post, no_retry_sleep):
    mock_post.side_effect = requests.exceptions.ReadTimeout("slow")
    outcome = LLMClient(provider="openrouter", api_key="k", model="m").call([{"role": "user", "content": "Hi"}])
    assert outcome.kind == OPERATIONAL and outcome.cause == "delivery_uncertain" and outcome.dispatched
    assert mock_post.call_count == 1


@patch("worker.services.llm_client.requests.post")
def test_a_404_with_nothing_to_relax_is_no_compatible_endpoint(mock_post, no_retry_sleep):
    outcome = _call(mock_post, _error(404, '{"error":{"message":"not found"}}'), provider="openai")
    assert outcome.kind == OPERATIONAL and outcome.cause == "no_compatible_endpoint"


def test_missing_credentials_are_not_dispatched():
    outcome = LLMClient(provider="openrouter", api_key="", model="m").call([{"role": "user", "content": "Hi"}])
    assert outcome.kind == OPERATIONAL and outcome.cause == "missing_config" and not outcome.dispatched


@patch("worker.services.llm_client.requests.post")
def test_an_error_body_stays_out_of_ordinary_logs(mock_post, no_retry_sleep, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    _call(mock_post, _error(400, json.dumps({"error": {"message": f"echo of the request: {SENTINEL}"}})))
    _call(mock_post, _error(401, json.dumps({"error": {"message": f"bad key {SENTINEL}"}})))
    ordinary = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert ordinary and not any(SENTINEL in m for m in ordinary)


@patch("worker.services.llm_client.requests.post")
def test_an_in_body_error_message_stays_out_of_ordinary_logs(mock_post, no_retry_sleep, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    body = {"error": {"code": 502, "message": f"echo of the request: {SENTINEL}", "metadata": {"error_type": "server"}}}
    _call(mock_post, _ok_body(body))
    ordinary = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any("error_type=server" in m for m in ordinary)
    assert not any(SENTINEL in m for m in ordinary)


@patch("worker.services.llm_client.requests.post")
def test_an_in_body_refusal_keeps_its_stated_reason(mock_post, no_retry_sleep):
    body = {"error": {"code": 403, "message": "fixture reason", "metadata": {"error_type": "refusal"}}}
    outcome = _call(mock_post, _ok_body(body))
    assert outcome.kind == DECLINED and outcome.reason_text == "fixture reason"


# --- classification of a 200 ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "kind", "cause"),
    [
        (_openai('{"translations": [{"id": "a", "translation": "Hi"}]}', finish="length"), UNUSABLE, "truncated"),
        (_openai('{"translations": []}', finish="model_context_window_exceeded"), UNUSABLE, "context_exhausted"),
        (_openai('{"translations": []}', finish="error"), UNUSABLE, "error"),
        (_openai("I'm sorry, but I can't translate this content.", finish="error"), DECLINED, "prose_decline"),
        (_openai("", finish="content_filter"), PROVIDER_BLOCKED, "finish_content_filter"),
        (_openai(None, refusal="fixture reason"), DECLINED, "provider_message_refusal"),
        # OpenRouter's documented shape for a model's refusal: the refusal string with content_filter.
        (_openai(None, finish="content_filter", refusal="fixture reason"), DECLINED, "provider_message_refusal"),
        (_openai("", finish="content_filter", refusal="  "), PROVIDER_BLOCKED, "finish_content_filter"),
        (_openai("", finish="SAFETY", refusal="fixture reason"), DECLINED, "provider_message_refusal"),
        (_openai(""), UNUSABLE, "empty"),
        # An error inside the 200 body is read like an HTTP error body.
        (_choice_error("content_policy_violation"), PROVIDER_BLOCKED, "content_policy_violation"),
        (_choice_error("refusal"), DECLINED, "provider_error_refusal"),
        (_choice_error("invalid_request", content='{"translations": [{"id": "a"'), UNUSABLE, "error_invalid_request"),
        (_top_error("content_policy_violation"), PROVIDER_BLOCKED, "content_policy_violation"),
        (_top_error("refusal"), DECLINED, "provider_error_refusal"),
        # The provider failing mid-generation is operational, as it would be over HTTP.
        (_choice_error("server", content='{"translations": [{"id": "a"'), OPERATIONAL, "upstream_server"),
        (_top_error("provider_unavailable"), OPERATIONAL, "upstream_provider_unavailable"),
        (_top_error("provider_overloaded"), OPERATIONAL, "upstream_provider_overloaded"),
        (_top_error("rate_limit_exceeded"), OPERATIONAL, "rate_limited"),
        (_top_error("timeout"), OPERATIONAL, "upstream_timeout"),
        # A null message is an empty one, not a crash; an empty or null error is no error.
        (_ok_body({"choices": [{"message": None, "finish_reason": "error"}]}), UNUSABLE, "error"),
        (_ok_body({"choices": [{"message": None, "finish_reason": "stop"}]}), UNUSABLE, "empty"),
        (
            _ok_body({"choices": [{"message": {"content": "Hello"}, "finish_reason": "stop", "error": {}}]}),
            PRODUCED,
            "",
        ),
        (
            _ok_body({"choices": [{"message": {"content": "Hello"}, "finish_reason": "stop"}], "error": None}),
            PRODUCED,
            "",
        ),
        (_openai("ha " * 300), UNUSABLE, "repetition"),
        (_openai("[Translation omitted: unable to translate]"), DECLINED, "bracketed_meta_clause"),
        (_openai("[Illegible]"), UNREADABLE, "bracketed_illegible"),
        (_openai("(sparkle)"), PRODUCED, ""),
        (_openai("I'm sorry, I can't go with you."), PRODUCED, ""),
    ],
)
@patch("worker.services.llm_client.requests.post")
def test_a_reply_is_classified_before_anyone_parses_it(mock_post, response, kind, cause):
    outcome = _call(mock_post, response)
    assert (outcome.kind, outcome.cause) == (kind, cause)
    assert outcome.dispatched
    # Usage is kept whatever the verdict: a rejected reply was still billed.
    assert (outcome.prompt_tokens, outcome.completion_tokens) == (50, 10)
    assert outcome.responder == "m-resolved"
    assert (outcome.content is not None) == (kind == PRODUCED)


@patch("worker.services.llm_client.requests.post")
def test_a_structured_refusal_keeps_the_models_words_for_review_only(mock_post, caplog):
    caplog.set_level(logging.INFO, logger="worker")
    outcome = _call(mock_post, _openai(None, refusal=f"I won't, {SENTINEL}"))
    assert outcome.kind == DECLINED and SENTINEL in outcome.reason_text
    assert SENTINEL not in outcome.describe()
    assert not any(SENTINEL in r.getMessage() for r in caplog.records if r.levelno >= logging.INFO)


@patch("worker.services.llm_client.requests.post")
def test_anthropic_max_tokens_is_truncated(mock_post):
    body = {
        "content": [{"type": "text", "text": '{"translations": []}'}],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 5, "output_tokens": 5},
    }
    mock_post.return_value = MagicMock(status_code=200, json=MagicMock(return_value=body), headers={})
    outcome = LLMClient(provider="anthropic", api_key="k", model="m").call([{"role": "user", "content": "Hi"}])
    assert (outcome.kind, outcome.cause) == (UNUSABLE, "truncated")


@patch("worker.services.llm_client.requests.post")
def test_complete_still_returns_the_raw_response_for_old_callers(mock_post):
    mock_post.return_value = _openai('{"a": 1}', finish="length")
    client = LLMClient(provider="openrouter", api_key="k", model="m")
    response = client.complete([{"role": "user", "content": "Hi"}])
    assert response is not None and response.truncated
    assert client.last_outcome is not None and client.last_outcome.cause == "truncated"


# --- the adapters --------------------------------------------------------------------------


@patch("worker.services.llm_client.requests.post")
def test_no_adapter_returns_a_truncated_reply_even_when_it_parses(mock_post):
    """OpenRouter's response-healing closes a cut-off object, so it parses. It is still not an answer."""
    healed = '{"translations": [{"id": "a", "translation": "Hi"}]}'
    mock_post.return_value = _openai(healed, finish="length")
    outcome = {}
    assert try_cloud_ai("openrouter", "k", "m", "prompt", SCHEMA, outcome=outcome) is None
    assert outcome["call"].cause == "truncated" and "verdict" not in outcome
    assert try_cloud_ai_vision("openrouter", "k", "m", "prompt", "AAAA", SCHEMA) is None
    assert try_cloud_ai_vision_batch("openrouter", "k", "m", [{"id": "region_0", "base64": "AA"}], SCHEMA) is None


@patch("worker.services.llm_client.requests.post")
def test_a_declined_vision_call_reads_as_no_answer(mock_post):
    mock_post.return_value = _openai("I'm sorry, but I can't review this image.")
    assert try_cloud_ai_vision("openrouter", "k", "m", "prompt", "AAAA", SCHEMA) is None


@patch("worker.services.llm_client.requests.post")
def test_an_unreadable_single_answer_is_reported_as_unreadable(mock_post):
    mock_post.return_value = _openai("[Illegible]")
    outcome = {}
    assert try_cloud_ai("openrouter", "k", "m", "prompt", outcome=outcome) is None
    assert outcome["verdict"].unreadable


# --- degenerate output ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Ha ha ha ha ha!",
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA!",
        "ドドドドドドドドドドドドドドドドドドドドドドドドドドドド",
        "No, no, no, no, no! " * 5,
        "あいうえおかきくけこさしすせそたちつてと" * 15,
        json.dumps({"translations": [{"id": str(i), "translation": "Yeah."} for i in range(40)]}),
    ],
)
def test_legitimate_repetition_is_not_degenerate(text):
    assert not looks_degenerate(text)


@pytest.mark.parametrize("text", ["ha " * 200, "あ" * 500, "I love you. " * 60, '{"t": "' + "la" * 300 + '"}'])
def test_a_long_loop_is_degenerate(text):
    assert looks_degenerate(text)
