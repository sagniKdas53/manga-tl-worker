"""Thin LLM HTTP client. Replaces duplicated request/retry/parse logic in

try_cloud_ai, try_cloud_ai_vision, and try_cloud_ai_vision_batch.
Includes native prompt caching support for OpenRouter and Anthropic.
"""

import copy
import json
import threading
import time
from dataclasses import dataclass

import requests
import urllib3
from tenacity import retry
from tenacity.retry import retry_if_exception_type
from tenacity.stop import stop_after_attempt
from tenacity.wait import wait_exponential

from worker.config import (
    get_llm_session,
    log_payload,
    logger,
)
from worker.provider_config import get_config_loader, get_provider_registry
from worker.services.call_outcome import (
    DECLINED,
    DELIVERY_UNCERTAIN,
    OPERATIONAL,
    PROVIDER_BLOCKED,
    REFUSAL_ERROR_TYPES,
    CallOutcome,
    classify_response,
    error_message,
    error_type,
    is_refusal_error,
    policy_code,
)
from worker.services.late_usage import new_call_id
from worker.services.provider_pins import pin_for, provider_preferences, served_by_pin
from worker.services.reasoning import current_answer_tokens, current_effort, plan_reasoning
from worker.services.refusal import REFUSED, Verdict, classify_structured, record_refusal_outcome
from worker.utils.rate_limit import enforce_rate_limit, record_llm_call

# Anthropic already sent max_tokens; everyone else was sending none at all, so the ceiling was
# whatever the routed model happened to default to. A QA pass over a dense page blew through it and
# came back truncated (out=3408) with no way for the caller to tell. Explicit and generous: a full
# QA verdict for ~16 regions runs well under this.
DEFAULT_MAX_OUTPUT_TOKENS = 8192

# OpenRouter-routed reasoning models (deepseek-v4-pro measured here) reason unboundedly with no
# budget sent: 74-81% of a normal call's output tokens on 2026-09-21, and on one page 8073/8192
# tokens went to reasoning with finish=length -- no content at all, four retries, 17.5 minutes for
# one page. `reasoning.max_tokens` keeps reasoning on (per the user's call -- capping, not
# disabling) while bounding it; OpenRouter requires the overall max_tokens to exceed this, so it
# stays well under DEFAULT_MAX_OUTPUT_TOKENS, leaving headroom comfortably above the ~1200 tokens
# of actual content a translation/QA chunk has needed in practice.
REASONING_MAX_TOKENS = 4096


class TransientAPIError(Exception):
    """Raised on retryable HTTP errors (429, 5xx, timeouts).

    ``cause`` is the stable code a :class:`CallOutcome` reports when the retries run out.
    """

    def __init__(self, message: str, status_code: int | None = None, cause: str = "transient"):
        super().__init__(message)
        self.status_code = status_code
        self.cause = cause


class PermanentAPIError(Exception):
    """Raised on non-retryable HTTP errors (400, 401, 403, etc.)."""

    def __init__(self, message: str, status_code: int | None = None, cause: str = "client_error"):
        super().__init__(message)
        self.status_code = status_code
        self.cause = cause


class DeliveryUncertainError(PermanentAPIError):
    """The request went out, but its reply never came back: it may have run, and been charged.

    Refusal plan section 3, "ambiguous delivery": a read timeout or a connection dropped after the
    request was sent. No provider we call takes an idempotency key (OpenRouter documents none), so
    sending the same request again could pay for it twice. It is not retried here, and the region
    it was for is reported as ``delivery_uncertain`` for a person to redo, never re-queued.
    A request that never left (no connection, a connect timeout) stays an ordinary transient error.
    """

    def __init__(self, message: str, call_id: str = ""):
        super().__init__(message, cause=DELIVERY_UNCERTAIN)
        self.call_id = call_id


def reply_lost(error: requests.exceptions.RequestException) -> bool:
    """Whether a network error came after the request was sent, so it may have run.

    ``requests`` raises ``ConnectTimeout`` when no connection opened, and wraps urllib3's
    ``MaxRetryError`` (refused, DNS, TLS) in ``ConnectionError`` for the same: nothing was sent.
    A read timeout, or a ``ConnectionError`` carrying urllib3's ``ProtocolError`` ("Connection
    aborted", the server hanging up mid-reply) or ``ReadTimeoutError`` (headers came, then the body
    stalled: ``requests`` raises that one as a ``ConnectionError``, not a ``ReadTimeout``), means
    the request was written and its reply lost. The same reasons count inside a ``MaxRetryError``.
    A bare ``Timeout`` names neither, so it is treated as lost: the cheap mistake is a review
    item, the expensive one a second charge.
    """
    if isinstance(error, requests.exceptions.ConnectTimeout):
        return False
    if isinstance(error, requests.exceptions.Timeout):
        return True
    if isinstance(error, requests.exceptions.ChunkedEncodingError):
        return True
    if isinstance(error, requests.exceptions.ConnectionError):
        cause = error.args[0] if error.args else None
        if isinstance(cause, urllib3.exceptions.MaxRetryError):
            cause = cause.reason
        return isinstance(cause, (urllib3.exceptions.ProtocolError, urllib3.exceptions.ReadTimeoutError))
    return False


class ContentRefusedError(PermanentAPIError):
    """An explicit upstream policy block. The same request will be blocked again.

    Raised only on a verified policy code (see :func:`call_outcome.policy_code`), before the
    schema step-down and before the 401/403 auth branch: a marked 403 is a verdict on this
    request, not on the credential, so it must not park the provider for every other job.
    """

    def __init__(self, message: str, status_code: int | None = None, code: str = ""):
        super().__init__(message, status_code=status_code, cause=code or "policy_block")
        self.code = code


ProviderBlockedError = ContentRefusedError


class ModelRefusalError(PermanentAPIError):
    """The provider reported the model's refusal as an HTTP error (OpenRouter ``error_type: refusal``).

    A decline, not a block and not a credential failure: the refusal ladder may ask another model,
    and the provider is not parked. Before this, the 403 it arrives as was read as a rejected key.
    """

    def __init__(self, message: str, status_code: int | None = None, reason: str = ""):
        super().__init__(message, status_code=status_code, cause="provider_error_refusal")
        # The error's own message: the stated reason the Reader shows. Never logged.
        self.reason = reason


def is_content_refusal(body: str) -> bool:
    """True when an error body carries a verified policy code. Kept under its old name.

    Alibaba (the only OpenRouter host for qwen3.7-flash) answers 400 ``data_inspection_failed``,
    non-deterministically across identical requests; it used to be mistaken for an unsupported
    json_schema and retried in json_object mode. This used to match words in the message as well
    ("inappropriate content", "content policy"); a word in prose is not evidence of a block.
    """
    return bool(policy_code(body))


@dataclass
class LLMResponse:
    """Normalized response from any LLM provider."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    # Anthropic bills cache *writes* at a premium and reports them separately from input_tokens.
    # Nothing read them before, so the premium on the first call of every session was invisible.
    cache_write_tokens: int = 0
    model: str = ""
    provider: str = ""
    cost: float | None = None
    # "authoritative" when the provider reported the cost itself, "estimated" from the local rate
    # table, "free"/"unknown" otherwise. A total built from mixed sources is only as good as its
    # worst entry, which is why the source travels with the number.
    cost_source: str = ""
    # OpenRouter's generation id (gen-...). Without it a call cannot be looked up after the fact,
    # which is what made spend impossible to reconcile against an invoice.
    generation_id: str = ""
    # Which upstream endpoint OpenRouter actually routed to. Same model id, different silicon —
    # the first thing worth knowing when a page is unexpectedly slow, costly, or garbled.
    upstream_provider: str = ""
    # OpenRouter rewrites :floor/:nitro suffixes, so what ran is not always what was asked for.
    model_resolved: str = ""
    duration_ms: int | None = None
    # "stop" on a complete answer, "length" when the model ran out of output budget. Callers that
    # parse structured JSON must check this: OpenRouter's response-healing plugin closes a truncated
    # object so json.loads() still succeeds, and the result looks valid while having silently lost
    # its trailing fields.
    finish_reason: str = ""
    # The provider said outright that it refused. Every signal for this was being discarded:
    # Anthropic's `stop_reason: "refusal"` was collapsed to "stop" along with everything that
    # was not `max_tokens`, OpenAI's `finish_reason: "content_filter"` was read and never
    # checked, and `message.refusal` was never read at all. A refusal then looked exactly like a
    # clean completion, which is why it was retried on the model that gave it.
    refused: bool = False
    refusal_reason: str = ""
    refusal_category: str = ""
    # The model's own words when it declined through a structured field (OpenAI's
    # ``message.refusal``). For the authorized review surfaces only; never logged.
    refusal_text: str = ""
    # A verified policy code from an error carried inside a 200 body (OpenRouter reports an error
    # that happens during or after generation that way). Classified as a provider block.
    blocked_code: str = ""
    # OpenRouter's error_type for an error carried inside a 200 body, lower-cased; "" when none.
    # An operational one (rate limit, overload, timeout) is classified operational, not unusable.
    body_error_type: str = ""

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


# Provider cooldown registry.
#
# These are read and written from every job thread. Individual dict operations are atomic under the
# GIL, but the 429 bookkeeping is a read-modify-write (get, +1, set) and interleaved 429s from the
# same provider collapsed into a single increment — so the exponential backoff never escalated
# under exactly the load that produces concurrent 429s. _STATE_LOCK guards the compound updates;
# plain single-key reads elsewhere are left unlocked deliberately, since a stale cooldown read only
# costs one extra attempt.
_STATE_LOCK = threading.Lock()
PROVIDER_COOLDOWNS: dict[str, float] = {}
PROVIDER_CONSECUTIVE_429S: dict[str, int] = {}

# Providers that answered 401/403, and until when to stop asking. Deliberately separate from
# PROVIDER_COOLDOWNS: a rate-limit cooldown is worth waiting out, a bad credential is not, so this
# one short-circuits without sleeping.
PROVIDER_AUTH_FAILURES: dict[str, float] = {}

# (provider, model) pairs that answered 400 to a structured-output request, so every later call
# asks in the plainer form straight away (AUDIT-W15, manga-tl#193). A client is built per call, so
# a flag on the client alone was forgotten and each request paid one failed call first. Kept for
# the worker's lifetime: a model's support for json_schema doesn't change between calls.
DEGRADED_FORMATS: set[tuple[str, str]] = set()

# (provider, model) pairs that rejected a schema as sent but accepted its strict form (see
# strict_json_schema), so later calls send the strict form straight away. Added only once a strict
# request succeeds, for the same reason as DEGRADED_FORMATS.
STRICT_FORMATS: set[tuple[str, str]] = set()


def strict_json_schema(schema: dict) -> dict:
    """The same schema in the form strict structured-output hosts insist on.

    Some hosts (Meta's and Google's among those behind OpenRouter, 2026-12) reject any schema in
    which an object allows unlisted keys, or in which a property is not listed as required. Both
    are legal JSON Schema, and our schemas used both, so those hosts answered 400 and we fell back
    to plain JSON mode, where the model chose its own key names and nothing could be read.

    The strict form closes every object and lists every property as required. A property that was
    optional becomes nullable instead, so the model can still say "nothing here" -- readers must
    accept null wherever a key used to be optional. Returns a copy; a schema already in this form
    comes back equal.
    """

    def nullable(prop: dict) -> dict:
        kind = prop.get("type")
        if isinstance(kind, str):
            prop = {**prop, "type": [kind, "null"]}
        elif isinstance(kind, list):
            if "null" not in kind:
                prop = {**prop, "type": [*kind, "null"]}
        else:
            return {"anyOf": [prop, {"type": "null"}]}
        if isinstance(prop.get("enum"), list) and None not in prop["enum"]:
            prop["enum"] = [*prop["enum"], None]
        return prop

    def walk(node):
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        node = {key: walk(value) for key, value in node.items()}
        properties = node.get("properties")
        if isinstance(properties, dict):
            required = set(node.get("required") or [])
            node["properties"] = {
                name: (prop if name in required else nullable(prop)) for name, prop in properties.items()
            }
            node["required"] = list(properties)
            node["additionalProperties"] = False
        return node

    strict = walk(copy.deepcopy(schema))
    assert isinstance(strict, dict)
    return strict


def response_format_for(provider: str, model: str) -> str:
    """Which form of structured output this worker now sends the model: "loose", "strict" or
    "json_object". Recorded with each translation run so an A/B compares like with like."""
    if (provider, model) in DEGRADED_FORMATS:
        return "json_object"
    if (provider, model) in STRICT_FORMATS:
        return "strict"
    return "loose"


COOLDOWN_BASE_SECONDS = 10.0
COOLDOWN_MAX_SECONDS = 120.0
# Long enough to cover the whole retry ladder above a single job, short enough that fixing the key
# recovers without a worker restart.
AUTH_FAILURE_COOLDOWN_SECONDS = 300.0


def provider_park_remaining(provider: str | None, model: str | None = None) -> float:
    """Seconds until a parked provider's key may be tried again; 0 when it is not parked.

    With a model pinned on OpenRouter, a rejected BYOK key parks only that pin
    (``openrouter|pin:<slug>``, see ``LLMClient``), so the pin's park counts too.
    """
    if not provider:
        return 0.0
    key = provider.lower().strip()
    until = PROVIDER_AUTH_FAILURES.get(key, 0.0)
    pin = pin_for(model) if model and key == "openrouter" else None
    if pin:
        until = max(until, PROVIDER_AUTH_FAILURES.get(f"{key}|pin:{pin}", 0.0))
    return max(0.0, until - time.time())


class ProviderParked(Exception):
    """Nothing in this job could run: every route it may use is on a parked provider.

    Raised instead of a failure so the job is deferred until the park lapses without spending an
    attempt (refusal plan §5). ``retry_after`` is in seconds.
    """

    def __init__(self, provider: str, retry_after: float):
        super().__init__(f"Provider {provider} is parked after a rejected key; retrying in {retry_after:.0f}s")
        self.provider = provider
        self.retry_after = retry_after


def is_provider_auth_parked(provider: str | None, model: str | None = None) -> bool:
    """True while a provider's key is known-rejected and calls to it short-circuit.

    With ``model``, a parked OpenRouter pin for that model counts too (``provider_park_remaining``).

    Callers use this to decide whether falling back across a provider boundary is warranted.
    Normally it is not — a chapter pinned to a provider presumably wants that provider — but a
    pinned provider parked here will refuse every request until the cooldown lapses, so staying
    on it means failing the whole chapter rather than degrading to a working one.
    """
    return provider_park_remaining(provider, model) > 0


def cooldown_key(provider: str, model: str | None = None) -> str:
    """The key a 429 cooldown is kept under.

    A direct provider's key has one rate limit, so its cooldown is provider-wide. OpenRouter's 429s
    come from one model's upstream (or the BYOK key behind a pin), so its cooldown is per model:
    keyed on the provider alone, one model's 429 paused every OpenRouter call, including the
    app-level fallback to a different model.
    """
    if provider == "openrouter" and model:
        return f"{provider}|{model}"
    return provider


def is_cooling_down(provider: str | None, model: str | None = None) -> bool:
    """True while a 429 cooldown covers this provider (or, on OpenRouter, this model)."""
    if not provider:
        return False
    now = time.time()
    return (
        PROVIDER_COOLDOWNS.get(provider, 0.0) > now or PROVIDER_COOLDOWNS.get(cooldown_key(provider, model), 0.0) > now
    )


def wait_for_cooldown(provider: str, max_wait: float = 60.0):
    """Block if provider is in cooldown."""
    cooldown_until = PROVIDER_COOLDOWNS.get(provider, 0.0)
    remaining = cooldown_until - time.time()
    if remaining > 0:
        sleep_time = min(remaining, max_wait)
        logger.info(f"Provider '{provider}' is on cooldown. Sleeping for {sleep_time:.1f}s...")
        time.sleep(sleep_time)


# Provider endpoint registry.
#
# Mutated in place rather than rebound, because translation.py and the test suite hold references
# to this exact dict.
PROVIDER_REGISTRY: dict[str, dict] = get_provider_registry()


def reload_provider_registry() -> None:
    """Rebuild PROVIDER_REGISTRY from the current provider configuration."""
    PROVIDER_REGISTRY.clear()
    PROVIDER_REGISTRY.update(get_provider_registry())


def normalize_model_name(provider: str, model: str) -> str:
    """Normalize model name for specific direct provider endpoints."""
    prov = provider.lower().strip()
    norm = model.strip()
    if prov == "gemini":
        norm = norm.removeprefix("google/").removeprefix("models/").removesuffix(":free")
    elif prov == "nvidia":
        norm = norm.removesuffix(":free")
    elif prov == "neurometric":
        norm = norm.removeprefix("neurometric/")
    elif prov in ("openai", "anthropic"):
        norm = norm.removesuffix(":free")
    return norm


class LLMClient:
    """Thin HTTP client for LLM providers with automatic retry and prompt caching."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str = "",
        request_id: str = "",
        routing_strategy: str | None = None,
        session_id: str | None = None,
    ):
        self.provider = provider
        self.api_key = api_key
        self.request_id = request_id
        self.routing_strategy = routing_strategy
        self.session_id = session_id
        self.req_prefix = f"[{request_id}] " if request_id else ""

        # PROVIDER_REGISTRY was built once at import, so editing providers.json needed a worker
        # restart to take effect — while the backend has had ProviderConfigCache.reload() all
        # along. Pick up an edited file here instead: one stat on a call that is about to spend
        # seconds in HTTP.
        if get_config_loader().reload_if_changed():
            reload_provider_registry()

        provider_info = PROVIDER_REGISTRY.get(provider, {})
        self.url = provider_info.get("url", "")
        self.is_anthropic = provider_info.get("is_anthropic", False)
        self.rate_limits = provider_info.get("rate_limits")
        raw_model = model or provider_info.get("default_model", "")
        self.model = normalize_model_name(provider, raw_model)

        self.headers = {"Content-Type": "application/json"}
        auth_header = provider_info.get("auth_header", "Authorization")
        auth_prefix = provider_info.get("auth_prefix", "Bearer ")
        if api_key:
            self.headers[auth_header] = f"{auth_prefix}{api_key}"
        if extra := provider_info.get("extra_headers"):
            self.headers.update(extra)

        # The OpenRouter host this model is pinned to (BYOK), if any; see services/provider_pins.
        self.pin = pin_for(self.model) if provider == "openrouter" else None
        # Where this client's 429 cooldown and rejected-key park are kept. A pinned model's key is
        # the BYOK key behind the pin, so a rejection parks the pin, not all of OpenRouter.
        self._cooldown_key = cooldown_key(provider, self.model)
        self._auth_key = f"{provider}|pin:{self.pin}" if self.pin else provider
        self._degraded_format = (self.provider, self.model) in DEGRADED_FORMATS
        self._strict_format = (self.provider, self.model) in STRICT_FORMATS
        # What a 404 from OpenRouter's routing has turned off for this client's calls: "hosts" (the
        # quantization and ignore filters), "reasoning", "require_parameters". See _relax_routing.
        self._relaxed_routing: set[str] = set()
        # The reasoning field this client sends to OpenRouter (refusal plan §6). The job's effort
        # for its stage, gated on the model's catalogued capability; unset keeps the old budget.
        self._reasoning_plan = None
        # The typed result of the most recent call(); see CallOutcome.
        self.last_outcome: CallOutcome | None = None

    def complete(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        response_schema: dict | None = None,
    ) -> LLMResponse | None:
        """Send a completion request with retries. The parsed response, or None when none came back.

        Kept for callers that read the raw response. The typed result of the same call is on
        ``self.last_outcome``; new code should call :meth:`call` and branch on its kind.
        """
        return self.call(messages, system_prompt=system_prompt, response_schema=response_schema).response

    def _operational(self, cause: str, *, dispatched: bool, status_code: int | None = None) -> CallOutcome:
        outcome = CallOutcome(
            OPERATIONAL,
            cause=cause,
            provider=self.provider,
            model=self.model,
            dispatched=dispatched,
            status_code=status_code,
        )
        if cause == "rate_limited":
            outcome.retry_after = max(0.0, PROVIDER_COOLDOWNS.get(self._cooldown_key, 0.0) - time.time()) or None
        return outcome

    def call(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        response_schema: dict | None = None,
    ) -> CallOutcome:
        """Send a completion request and say what it came to. Never raises for a provider failure.

        Classification happens here, once, for every adapter (text, vision, structured, batch,
        redo): an explicit provider block, a decline, an unusable reply (truncated, context
        exhausted, error finish, empty, degenerate) and operational failures all come back as
        distinct kinds before any caller parses or heals the content. A rung skipped because its
        provider is parked or cooling down reports ``dispatched=False``.
        """
        outcome = self._call(messages, system_prompt, response_schema)
        self.last_outcome = outcome
        if outcome.kind != "produced":
            logger.warning(f"{self.req_prefix}LLM call {outcome.describe()}")
        return outcome

    def _call(self, messages, system_prompt, response_schema) -> CallOutcome:
        if not self.url or not self.api_key:
            logger.warning(f"{self.req_prefix}Missing URL or API key for provider '{self.provider}'")
            return self._operational("missing_config", dispatched=False)

        auth_failed_until = max(
            PROVIDER_AUTH_FAILURES.get(self.provider, 0.0), PROVIDER_AUTH_FAILURES.get(self._auth_key, 0.0)
        )
        if time.time() < auth_failed_until:
            whose = (
                f"pin '{self.pin}'"
                if self.pin and self._auth_key in PROVIDER_AUTH_FAILURES
                else f"provider '{self.provider}'"
            )
            logger.warning(
                f"{self.req_prefix}Skipping {whose} — its API key was rejected; "
                f"not retrying for another {auth_failed_until - time.time():.0f}s."
            )
            return self._operational("auth_parked", dispatched=False)

        wait_for_cooldown(self._cooldown_key)
        if is_cooling_down(self.provider, self.model):
            logger.warning(f"{self.req_prefix}Skipping '{self._cooldown_key}' — still in cooldown")
            return self._operational("cooldown", dispatched=False)

        enforce_rate_limit(self.provider, self.rate_limits)

        payload = self._build_payload(messages, system_prompt, response_schema)
        self._inject_routing_and_caching(payload)

        try:
            response = self._execute_with_retry(payload)
        except ModelRefusalError as e:
            # A decline reported as an error: no retry and no auth park; the ladder decides what next.
            verdict = Verdict(REFUSED, e.cause)
            record_refusal_outcome(self.provider, self.model, verdict, stage="llm_client")
            return CallOutcome(
                DECLINED,
                cause=e.cause,
                provider=self.provider,
                model=self.model,
                dispatched=True,
                status_code=e.status_code,
                reason_text=e.reason,
            )
        except ContentRefusedError as e:
            # A verdict on this request. No retry, no schema step-down, no auth park.
            return CallOutcome(
                PROVIDER_BLOCKED,
                cause=e.code or "policy_block",
                provider=self.provider,
                model=self.model,
                dispatched=True,
                status_code=e.status_code,
            )
        except (TransientAPIError, PermanentAPIError) as e:
            # The message can carry the provider's raw body, which may echo the request: codes
            # only at warning level, the body at debug.
            if self.pin:
                # Handled like any other failure (the app-level fallback runs); named so a run of
                # these points at the key behind the pin (empty prepay, rate limit), not the model.
                logger.error(
                    f"{self.req_prefix}BYOK pin failed: model={self.model} provider={self.pin} "
                    f"status={e.status_code} cause={e.cause}"
                )
            else:
                logger.error(
                    f"{self.req_prefix}LLM call failed for provider '{self.provider}': "
                    f"{type(e).__name__} cause={e.cause} status={e.status_code}"
                )
            logger.debug(f"{self.req_prefix}LLM failure detail: {e}")
            return self._operational(e.cause, dispatched=True, status_code=e.status_code)

        return classify_response(
            response, provider=self.provider, model=self.model, expected_json=bool(response_schema)
        )

    def _build_payload(
        self,
        messages: list[dict],
        system_prompt: str | None = None,
        response_schema: dict | None = None,
    ) -> dict:
        """Build provider-specific request payload."""
        payload = {}
        if self.is_anthropic:
            payload = {
                "model": self.model,
                "max_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
                "messages": messages,
            }
            if system_prompt:
                payload["system"] = [
                    {
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            if response_schema and not self._degraded_format:
                # Anthropic has no `response_format`; the Messages API spells structured output as
                # output_config.format, and its json_schema variant takes the schema directly
                # rather than the OpenAI name/schema/strict wrapper used below.
                payload["output_config"] = {
                    "format": {
                        "type": "json_schema",
                        "schema": response_schema,
                    }
                }
        else:
            payload = {
                "model": self.model,
                "messages": list(messages),
                "max_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            }
            if system_prompt:
                payload["messages"].insert(
                    0,
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                )

            if response_schema and self._degraded_format:
                # Remembered from an earlier 400: ask for plain JSON, as the retry after it did.
                payload["response_format"] = {"type": "json_object"}
                if self.provider == "openrouter":
                    payload["plugins"] = [{"id": "response-healing"}]
            elif response_schema:
                if self.provider == "nvidia":
                    payload["response_format"] = {"type": "json_object"}
                else:
                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "structured_output",
                            "schema": strict_json_schema(response_schema) if self._strict_format else response_schema,
                            "strict": True,
                        },
                    }
                    if self.provider == "openrouter":
                        payload["plugins"] = [{"id": "response-healing"}]

            if self.provider == "openrouter":
                plan = self._plan_reasoning()
                payload["max_tokens"] = plan.max_tokens
                if plan.reasoning is not None:
                    payload["reasoning"] = dict(plan.reasoning)

        return payload

    def _plan_reasoning(self):
        if self._reasoning_plan is None:
            effort = current_effort()
            capability = get_config_loader().reasoning_capability(self.provider, self.model) if effort else None
            self._reasoning_plan = plan_reasoning(
                capability,
                effort,
                answer_tokens=current_answer_tokens(),
                floor=DEFAULT_MAX_OUTPUT_TOKENS,
                legacy_budget=REASONING_MAX_TOKENS,
            )
            if self._reasoning_plan.note:
                logger.info(
                    f"{self.req_prefix}Reasoning for {self.model}: effort={effort} -> "
                    f"{self._reasoning_plan.reasoning} ({self._reasoning_plan.note})"
                )
        return self._reasoning_plan

    def _inject_routing_and_caching(self, payload: dict):
        """Inject routing parameters, OpenRouter prompt caching, and session tracking."""
        if self.provider != "openrouter":
            return

        # Ask OpenRouter to report what the call actually cost. It knows which endpoint served the
        # request and what the cache discount came to; a local rate table can only guess at both.
        payload["usage"] = {"include": True}

        # One function decides the provider block for every OpenRouter call (services/provider_pins):
        # a pinned model goes only to its pin, anything else keeps Routing Strategy and the host
        # filters, relaxed for the rest of this client's calls by a routing 404 (_relax_routing).
        provider = provider_preferences(
            self.model,
            self.routing_strategy,
            has_schema="response_format" in payload,
            relaxed=self._relaxed_routing,
        )
        if provider.get("require_parameters") and "reasoning" in self._relaxed_routing:
            payload.pop("reasoning", None)
        if provider:
            payload["provider"] = provider

        # Inject OpenRouter cache_control on system prompt if present
        if "messages" in payload:
            for msg in payload["messages"]:
                if msg.get("role") == "system":
                    content = msg.get("content")
                    if isinstance(content, str):
                        msg["content"] = [
                            {
                                "type": "text",
                                "text": content,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ]
                    break

        # Sticky routing: OpenRouter keeps a session's calls on one host, the one holding their
        # prompt cache. It reads session_id at the top level of the body; this used to go under
        # "extra_body", an OpenAI-SDK idiom that raw JSON sends as a key OpenRouter ignores.
        session_id = self.session_id or get_llm_session()
        if session_id:
            payload["session_id"] = session_id

    def _step_down_format(self, payload: dict, detail: str) -> bool:
        """Answer a 400 to a json_schema request with the next form to try. False when none is left.

        First the strict form of the same schema, which strict hosts accept; only then plain JSON
        mode, which keeps the call alive but lets the model choose its own key names. A schema
        already in strict form goes straight to plain JSON.
        """
        response_format = payload.get("response_format")
        if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
            return False
        if not self._strict_format:
            self._strict_format = True
            sent = response_format["json_schema"]["schema"]
            strict = strict_json_schema(sent)
            if strict != sent:
                logger.warning(f"{self.req_prefix}400 with json_schema — retrying with its strict form: {detail[:300]}")
                response_format["json_schema"]["schema"] = strict
                return True
        if self._degraded_format:
            return False
        logger.warning(f"{self.req_prefix}400 with json_schema — degrading to json_object: {detail[:300]}")
        payload["response_format"] = {"type": "json_object"}
        self._remember_degraded_format()
        return True

    def _remember_degraded_format(self) -> None:
        # Only this client steps down for now. The pair joins DEGRADED_FORMATS once a degraded
        # request actually succeeds, so a 400 that had another cause does not pin the model to
        # the weaker format for every later client.
        self._degraded_format = True

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(TransientAPIError),
        reraise=True,
    )
    def _execute_with_retry(self, payload: dict) -> LLMResponse:
        """Execute HTTP request with Tenacity backoff."""
        start = time.perf_counter()
        while True:
            # Refusal plan §6: an immutable ID per outbound request, assigned before it is sent and
            # carried by its usage record, on time or late (services/late_usage.py).
            call_id = new_call_id()
            try:
                response = requests.post(self.url, headers=self.headers, json=payload, timeout=(10, 45))
            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ) as e:
                if reply_lost(e):
                    # Codes and the call ID only: the message can name the URL, never the body.
                    logger.warning(
                        f"{self.req_prefix}Reply lost after sending (call_id={call_id}, "
                        f"provider={self.provider}, model={self.model}, {type(e).__name__}); it may "
                        "have been charged, so it is not sent again"
                    )
                    raise DeliveryUncertainError(f"Reply lost: {type(e).__name__}", call_id=call_id) from e
                if isinstance(e, requests.exceptions.Timeout):
                    raise TransientAPIError(f"Timeout: {e}", cause="deadline") from e
                raise TransientAPIError(f"Connection error: {e}", cause="connection") from e

            if response.status_code == 429:
                cooldown_time = self._register_rate_limit(response.headers.get("Retry-After"))
                # A pinned model's 429 is retried like any other: the translation ladder has no
                # model fallback for a rate limit, so giving up here would only fail the region.
                raise TransientAPIError(
                    f"Rate limited (429), cooldown: {cooldown_time}s", status_code=429, cause="rate_limited"
                )

            # An explicit policy block, on any 4xx: before the schema step-down (it would only send
            # the same blocked content again) and before the auth branch (a marked 403 is about
            # this request, not the key, and must not park the provider for every other job).
            if 400 <= response.status_code < 500:
                code = policy_code(response.text)
                if code:
                    raise ContentRefusedError(
                        f"Blocked by upstream policy ({response.status_code}, {code})",
                        status_code=response.status_code,
                        code=code,
                    )
                # The model's own refusal, reported as an error. Same placement and same reason:
                # about this request, so it must not reach the step-down or park the provider.
                if is_refusal_error(response.text):
                    raise ModelRefusalError(
                        f"Model refused ({response.status_code}, refusal)",
                        status_code=response.status_code,
                        reason=error_message(response.text),
                    )

            # Settling the output format is not a transient failure, so it does not spend one of the
            # three attempts or wait out a backoff: the next form is sent at once. Each step can
            # happen once per client, so this loop ends.
            if response.status_code == 400 and self._step_down_format(payload, response.text):
                continue
            break

        if response.status_code == 400 and not self._degraded_format and "output_config" in payload:
            # Structured outputs are not available on every Anthropic model, and there is no
            # json_object tier to step down to. Drop the constraint and let the caller's JSON
            # system prompt carry it — which is exactly the behaviour before it was added.
            logger.warning(f"{self.req_prefix}400 with output_config — dropping structured output")
            payload.pop("output_config")
            self._remember_degraded_format()
            raise TransientAPIError("Dropping unsupported output_config", status_code=400, cause="format_rejected")

        if response.status_code >= 500:
            raise TransientAPIError(
                f"Server error: {response.status_code}", status_code=response.status_code, cause="upstream_error"
            )

        if response.status_code == 404:
            self._relax_routing(payload, response.text)

        if response.status_code in (401, 403):
            # A bad credential does not heal inside a job, but every layer above this one retries:
            # batch, then a retry pass, then per-region individual fallback, then the RQ job itself
            # up to 3 times. On the 2026-08-02 drained run one invalid neurometric key produced 323
            # identical 401s and failed 11 of 50 translation jobs. Parking the provider on cooldown
            # makes call() short-circuit the rest of those attempts and says why, once, loudly.
            with _STATE_LOCK:
                PROVIDER_AUTH_FAILURES[self._auth_key] = time.time() + AUTH_FAILURE_COOLDOWN_SECONDS
            # A pinned call's key is the BYOK key behind the pin, so only models on that pin are parked.
            whose = f"pin '{self.pin}' (BYOK key)" if self.pin else f"provider '{self.provider}'"
            logger.error(
                f"{self.req_prefix}Authentication failed for {whose} ({response.status_code}) — "
                f"check its API key. Skipping it for {AUTH_FAILURE_COOLDOWN_SECONDS:.0f}s."
            )
            raise PermanentAPIError(
                f"Authentication failed for {whose} ({response.status_code}) — check its API "
                f"key. Skipping it for {AUTH_FAILURE_COOLDOWN_SECONDS:.0f}s. {response.text}",
                status_code=response.status_code,
                cause="auth_rejected",
            )

        if response.status_code == 404:
            raise PermanentAPIError(
                f"No compatible endpoint (404) — {response.text}", status_code=404, cause="no_compatible_endpoint"
            )
        if response.status_code >= 400:
            raise PermanentAPIError(
                f"Client error: {response.status_code} — {response.text}", status_code=response.status_code
            )

        if self._degraded_format:
            DEGRADED_FORMATS.add((self.provider, self.model))
        elif self._strict_format and isinstance(payload.get("response_format"), dict):
            STRICT_FORMATS.add((self.provider, self.model))
        return self._parse_response(response.json(), time.perf_counter() - start, call_id=call_id)

    def _relax_routing(self, payload: dict, detail: str) -> None:
        """Answer an OpenRouter routing 404 by turning off the filter that left no host, then retrying.

        Calling a host outside the filters beats failing the job. OpenRouter names the routing step
        that emptied the list (measured 2026-10-06): "Filter by Quantization" or "Filter by Ignored
        Providers" turn off the host filters. "Filter by Parameters" means no host supports every
        parameter, which require_parameters demands of a schema call: a model that cannot reason
        has no host for ``reasoning`` (Mistral Small 3.2: 404 with it, 200 without), so
        ``reasoning`` goes first and require_parameters stays, so no host can ignore the schema
        (CodeRabbit on #57). require_parameters goes only if the model still has no host, as the
        400 path drops a schema it cannot send. A 404 naming no step relaxes in that same order.
        Does nothing when the payload carries nothing left to relax: the caller's 404 handling runs.
        """
        try:
            error = json.loads(detail).get("error") or {}
        except (ValueError, AttributeError):
            error = {}
        step = str((error.get("metadata") or {}).get("failed_routing_step") or "")
        if not step and "No endpoints found" not in detail and "providers have been ignored" not in detail:
            return
        routing = payload.get("provider") or {}
        has_hosts = bool({"quantizations", "ignore"} & set(routing))
        has_reasoning = "require_parameters" in routing and "reasoning" in payload
        if step in ("Filter by Quantization", "Filter by Ignored Providers") or (not step and has_hosts):
            if not has_hosts:
                return
            relax, change = "hosts", "the host filters"
            routing.pop("quantizations", None)
            routing.pop("ignore", None)
        elif step in ("Filter by Parameters", "") and has_reasoning:
            relax, change = "reasoning", "the reasoning budget (no host takes it with require_parameters)"
            payload.pop("reasoning")
        elif step in ("Filter by Parameters", "") and "require_parameters" in routing:
            relax, change = "require_parameters", "require_parameters, so a host may ignore the schema"
            routing.pop("require_parameters")
            # Without require_parameters a host may take reasoning or not, so the cap goes back on.
            restored = self._plan_reasoning().reasoning
            if "reasoning" in self._relaxed_routing and restored is not None:
                payload["reasoning"] = dict(restored)
        else:
            return
        self._relaxed_routing.add(relax)
        logger.warning(
            f"{self.req_prefix}No OpenRouter host of {self.model} passes {step or 'the routing filters'}; "
            f"retrying without {change}: {detail[:200]}"
        )
        raise TransientAPIError(f"Retrying without OpenRouter {relax}", status_code=404, cause="routing_relaxed")

    def _register_rate_limit(self, retry_after: str | None) -> float:
        """Record a 429 and return the cooldown it installs.

        The consecutive-429 count is a read-modify-write over a dict shared by every job thread, so
        it has to be done under the lock or concurrent 429s lose increments and the backoff stays
        flat at exactly the moment it should be escalating.
        """
        cooldown_time = 10.0
        if retry_after and retry_after.isdigit():
            cooldown_time = float(retry_after)
        with _STATE_LOCK:
            consecutive = PROVIDER_CONSECUTIVE_429S.get(self._cooldown_key, 0) + 1
            PROVIDER_CONSECUTIVE_429S[self._cooldown_key] = consecutive
            multiplier = min(2 ** (consecutive - 1), COOLDOWN_MAX_SECONDS / COOLDOWN_BASE_SECONDS)
            cooldown_time = max(cooldown_time, COOLDOWN_BASE_SECONDS * multiplier)
            PROVIDER_COOLDOWNS[self._cooldown_key] = time.time() + cooldown_time
        return cooldown_time

    def _parse_response(self, data: dict, elapsed: float, call_id: str = "") -> LLMResponse:
        """Normalize response JSON from Anthropic or OpenAI format."""
        with _STATE_LOCK:
            PROVIDER_CONSECUTIVE_429S.pop(self._cooldown_key, None)
            PROVIDER_AUTH_FAILURES.pop(self._auth_key, None)

        # Only the OpenAI-shaped response carries these; the Anthropic branch leaves them at their
        # defaults and falls back to the local estimator.
        authoritative_cost = None
        byok_cost = None
        openrouter_fee = None
        refusal_text = ""
        generation_id = ""
        upstream_provider = ""
        model_resolved = ""
        body_error: dict | None = None

        if self.is_anthropic:
            # content[0] is not reliably the text block — a thinking block precedes it whenever
            # thinking is on — and .get("text") yields None on any block that is not text.
            content = next(
                (b.get("text") or "" for b in data.get("content", []) if b.get("type", "text") == "text"),
                "",
            )
            usage = data.get("usage", {})
            cached_tokens = usage.get("cache_read_input_tokens", 0) or 0
            cache_write_tokens = usage.get("cache_creation_input_tokens", 0) or 0
            # Anthropic reports input_tokens EXCLUDING cache reads and cache writes; the OpenAI
            # shape reports prompt_tokens INCLUDING them. Normalise onto the OpenAI convention so
            # cached_tokens is always a subset of prompt_tokens — the cache-hit ratio logged below
            # and the pricing downstream both depend on that being true.
            prompt_tokens = (usage.get("input_tokens", 0) or 0) + cached_tokens + cache_write_tokens
            completion_tokens = usage.get("output_tokens", 0) or 0
            total_tokens = prompt_tokens + completion_tokens
            # Anthropic spells it "max_tokens"; normalize onto the OpenAI vocabulary. Anything
            # else is carried through rather than flattened to "stop" -- "refusal" and
            # "model_context_window_exceeded" both used to read as a clean completion.
            anthropic_stop = (data.get("stop_reason") or "").strip()
            if anthropic_stop == "max_tokens":
                finish_reason = "length"
            elif anthropic_stop in ("refusal", "model_context_window_exceeded"):
                finish_reason = anthropic_stop
            else:
                finish_reason = "stop"
            # Anthropic does not break reasoning out of output_tokens; only whether it happened.
            reasoning_tokens = None
            reasoning_present = any(b.get("type") == "thinking" for b in data.get("content", []))
        else:
            choices = data.get("choices", [])
            # `or ""` rather than a .get default: providers send an explicit null content alongside
            # a refusal, and a default only applies to a *missing* key. json.loads(None) downstream
            # raises TypeError instead of reporting a parse failure.
            # A null "message" (seen on an error-finished choice) is read as an empty one, not
            # dereferenced: .get("message", {}) only defaults a *missing* key.
            first_choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            raw_message = first_choice.get("message")
            message: dict = raw_message if isinstance(raw_message, dict) else {}
            content = message.get("content") or ""
            finish_reason = first_choice.get("finish_reason") or ""
            usage = data.get("usage") or {}
            prompt_tokens = usage.get("prompt_tokens") or 0
            completion_tokens = usage.get("completion_tokens") or 0
            total_tokens = usage.get("total_tokens") or (prompt_tokens + completion_tokens)
            details = usage.get("prompt_tokens_details") or {}
            cached_tokens = details.get("cached_tokens") or 0
            cache_write_tokens = details.get("cache_write_tokens") or 0
            # OpenRouter (and OpenAI-shaped providers with reasoning models) report how much of
            # completion_tokens was spent thinking. A translation batch that hit finish=length with
            # 8073/8192 reasoning tokens (2026-09-21) was invisible here until the truncation.
            completion_details = usage.get("completion_tokens_details") or {}
            reasoning_tokens = completion_details.get("reasoning_tokens")
            reasoning_present = bool(reasoning_tokens) or bool(message.get("reasoning"))
            # Present only because _inject_routing_and_caching asks for it; absent on providers
            # that do not report a cost, which is what the estimator fallback is for.
            authoritative_cost = usage.get("cost")
            # A BYOK call's usage.cost is only OpenRouter's fee; what the provider charged the key
            # (Google credits, for an AI Studio pin) is cost_details.upstream_inference_cost. Read
            # alone, usage.cost under-reported such a call ~20x, and as 0 inside the free BYOK allowance.
            upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
            if usage.get("is_byok") and isinstance(upstream, (int, float)):
                byok_cost = float(upstream)
                openrouter_fee = float(authoritative_cost or 0.0)
                authoritative_cost = openrouter_fee + byok_cost
            refusal_field = message.get("refusal")
            refusal_text = refusal_field.strip() if isinstance(refusal_field, str) else ""
            generation_id = data.get("id") or ""
            upstream_provider = data.get("provider") or ""
            model_resolved = data.get("model") or ""
            # An error that happened during or after generation can only ride in the 200's body:
            # on the choice (with finish_reason "error"), or, with no choices at all, at the top.
            # An empty object is no error.
            for candidate in (first_choice.get("error"), data.get("error")):
                if isinstance(candidate, dict) and candidate:
                    body_error = candidate
                    break
            if body_error is not None and not finish_reason:
                finish_reason = "error"

        logger.info(f"{self.req_prefix}Provider={self.provider} Model={self.model} Time={elapsed:.2f}s")
        reasoning_str = (
            f"{reasoning_tokens}"
            if reasoning_tokens is not None
            else ("present, uncounted" if reasoning_present else "0")
        )
        logger.info(
            f"{self.req_prefix}Tokens in={prompt_tokens} out={completion_tokens} total={total_tokens} "
            f"reasoning={reasoning_str} finish={finish_reason or 'unknown'} "
            f"({completion_tokens / max(elapsed, 0.001):.0f} tok/s)"
        )

        if finish_reason == "length":
            logger.warning(
                f"{self.req_prefix}Response truncated at the output token limit "
                f"(out={completion_tokens}). Structured output past this point is lost."
            )

        if cached_tokens > 0:
            cache_ratio = cached_tokens / max(prompt_tokens, 1)
            logger.info(
                f"{self.req_prefix}Cache hit: {cached_tokens}/{prompt_tokens} tokens ({cache_ratio:.0%} cached)"
            )

        duration_ms = int(elapsed * 1000)
        cost, cost_source = record_llm_call(
            self.model,
            prompt_tokens,
            completion_tokens,
            provider=self.provider,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            total_tokens=total_tokens,
            generation_id=generation_id,
            upstream_provider=upstream_provider,
            model_resolved=model_resolved,
            duration_ms=duration_ms,
            authoritative_cost=authoritative_cost,
            call_id=call_id,
        )
        if cost is not None:
            logger.info(f"{self.req_prefix}Cost ({cost_source}): ${cost:.5f}")
        else:
            logger.warning(f"{self.req_prefix}Cost unknown for {self.model} — no price available")
        if byok_cost is not None:
            logger.info(
                f"{self.req_prefix}BYOK: ${byok_cost:.5f} billed to your {upstream_provider or 'provider'} key "
                f"+ ${openrouter_fee or 0.0:.5f} OpenRouter fee"
            )
        if generation_id:
            pin_note = f" (pinned to {self.pin})" if self.pin else ""
            logger.info(f"{self.req_prefix}Generation {generation_id} via {upstream_provider or 'unknown'}{pin_note}")
        if self.provider == "openrouter":
            # Every field of the call on one line, for grep: what was asked, who served it, what it cost.
            cost_str = f"${cost:.5f}" if cost is not None else "unknown"
            logger.info(
                f"{self.req_prefix}LLM call: model={self.model} served_by={upstream_provider or 'unknown'} "
                f"pin={self.pin or '-'} byok={'yes' if byok_cost is not None else 'no'} "
                f"tokens={prompt_tokens}/{completion_tokens} cost={cost_str} latency={duration_ms}ms"
            )
        if self.pin and not served_by_pin(self.pin, upstream_provider):
            logger.warning(
                f"{self.req_prefix}Pinned model {self.model} was served by '{upstream_provider}', not its pin "
                f"'{self.pin}': this call was not billed to the pinned key."
            )

        verdict = classify_structured(data, finish_reason=finish_reason, content=content)
        body_policy = ""
        body_type = ""
        if body_error is not None:
            # Read like an HTTP error body: a policy code is a provider block, a "refusal" type a
            # decline. Codes only at warning level; the error's message can echo the request.
            body_policy = policy_code(json.dumps({"error": body_error}))
            body_type = error_type(body_error)
            logger.warning(
                f"{self.req_prefix}Error inside a 200 reply: error_type={body_type or '-'} "
                f"code={body_error.get('code', '-')}{' policy=' + body_policy if body_policy else ''}"
            )
            logger.debug(f"{self.req_prefix}In-body error: {log_payload(body_error)}")
            if not body_policy and body_type in REFUSAL_ERROR_TYPES and not verdict.refused:
                verdict = Verdict(REFUSED, "provider_error_refusal")
                # The error's message is the stated reason, as on a 403 refusal. Never logged.
                refusal_text = refusal_text or error_message(body_error)
        if verdict.refused:
            logger.warning(
                f"{self.req_prefix}Provider reported a refusal "
                f"(reason={verdict.reason}{', category=' + verdict.category if verdict.category else ''}). "
                f"Raw body logged at debug for comparison against collected samples."
            )
            logger.debug(f"{self.req_prefix}Refused response body: {log_payload(data)}")
            record_refusal_outcome(self.provider, self.model, verdict, stage="llm_client")

        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
            model=self.model,
            provider=self.provider,
            cost=cost,
            cost_source=cost_source,
            generation_id=generation_id,
            upstream_provider=upstream_provider,
            model_resolved=model_resolved or self.model,
            duration_ms=duration_ms,
            finish_reason=finish_reason,
            refused=verdict.refused,
            refusal_reason=verdict.reason if verdict.refused else "",
            refusal_category=verdict.category,
            refusal_text=refusal_text if verdict.refused else "",
            blocked_code=body_policy,
            body_error_type=body_type,
        )
