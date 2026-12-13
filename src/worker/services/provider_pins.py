"""Provider pins: send a model only to the OpenRouter host that bills our own key (BYOK).

A key added to OpenRouter as BYOK (Google AI Studio today) is spent from that provider's credits,
but OpenRouter still routes the same model to other hosts (Vertex for Gemini) on OpenRouter
credits whenever its routing prefers them, whatever the dashboard says. Only the request itself
can stop that, so a pinned model is sent with ``provider.only`` and ``allow_fallbacks: false``.

Pins are exact model IDs, read from ``providerPins`` on the ``openrouter`` entry of providers.json
(reloaded with that file), or from ``OPENROUTER_PROVIDER_PINS`` (a JSON object) when it is set::

    "providerPins": {"google/gemini-3.8-flash": "google-ai-studio"}

A ``:free`` model is never pinned: OpenRouter serves those from its own free hosts, not from a key.

A pinned call that fails is handled like any other failed call, by the app-level fallback; only
OpenRouter's own provider fallback is switched off, so the model never runs on someone else's host.
"""

import json
import os
import threading

from worker.config import OPENROUTER_IGNORE_PROVIDERS, OPENROUTER_QUANTIZATIONS, OPENROUTER_REQUIRE_PARAMETERS, logger
from worker.provider_config import get_config_loader

PINS_ENV = "OPENROUTER_PROVIDER_PINS"

# Google's endpoints on OpenRouter come in tiers (``google-ai-studio/flex``, the standard
# ``google-ai-studio``, ``google-ai-studio/priority``), all billed to the same key at different
# prices. A pinned call prefers the tier its Routing Strategy asks for, the cheap one for
# Lowest Cost and the fast one for Highest Throughput, then the pin's other endpoints, so a model
# without that tier still runs on the pin. A pin that already names a tier keeps it.
TIER_BY_STRATEGY = {"lowest-cost": "flex", "highest-throughput": "priority"}
TIERED_PROVIDERS = frozenset({"google-ai-studio", "google-vertex"})

# Each distinct configuration problem is logged once per worker, not once per call.
_warned: set[str] = set()
_warned_lock = threading.Lock()


def _warn_once(message: str) -> None:
    with _warned_lock:
        if message in _warned:
            return
        _warned.add(message)
    logger.warning(message)


def _clean(raw: object, source: str) -> dict[str, str]:
    if not isinstance(raw, dict):
        _warn_once(f"[Pins] {source} is not a JSON object of model ID -> provider slug; ignoring it.")
        return {}
    pins: dict[str, str] = {}
    for model, slug in raw.items():
        if not isinstance(model, str) or not isinstance(slug, str) or not model.strip() or not slug.strip():
            _warn_once(f"[Pins] {source}: skipping malformed pin {model!r} -> {slug!r}.")
            continue
        model, slug = model.strip(), slug.strip()
        if model.endswith(":free"):
            _warn_once(f"[Pins] {source}: not pinning {model}; free models run on OpenRouter's own hosts.")
            continue
        pins[model] = slug
    return pins


def provider_pins() -> dict[str, str]:
    """Model ID -> provider slug. The env var wins over providers.json when it is set."""
    env = os.environ.get(PINS_ENV, "").strip()
    if env:
        try:
            return _clean(json.loads(env), PINS_ENV)
        except ValueError:
            _warn_once(f"[Pins] {PINS_ENV} is not valid JSON; falling back to providers.json.")
    openrouter = (get_config_loader().raw_data.get("providers") or {}).get("openrouter") or {}
    raw = openrouter.get("providerPins")
    return _clean(raw, "providers.json providerPins") if raw is not None else {}


def pin_for(model: str) -> str | None:
    """The provider slug a model is pinned to, or None. Exact IDs only, no prefix matching."""
    return provider_pins().get((model or "").strip())


def provider_preferences(
    model: str,
    routing_strategy: str | None,
    *,
    has_schema: bool,
    relaxed: frozenset[str] | set[str] = frozenset(),
) -> dict:
    """The ``provider`` block for one OpenRouter call; empty when there is nothing to send.

    Pinned: ``only`` the pin, no OpenRouter fallback, no ``sort`` and no host filters (the pin is
    the host choice); on a tiered provider, ``order`` puts the strategy's tier first (TIER_BY_STRATEGY). ``require_parameters`` still applies to a schema call, so the pinned host
    cannot quietly drop the schema. Unpinned: Routing Strategy's ``sort`` plus the host filters,
    unchanged. ``relaxed`` names what a routing 404 has already turned off (LLMClient._relax_routing).
    """
    pin = pin_for(model)
    provider: dict = {}
    if pin:
        provider = {"only": [pin], "allow_fallbacks": False}
        tier = TIER_BY_STRATEGY.get(routing_strategy or "")
        if tier and pin in TIERED_PROVIDERS:
            # With allow_fallbacks off, OpenRouter tries only the `order` list, in order: the tier,
            # then the pin's own routing among its endpoints. `only` still rules out every other host.
            provider["order"] = [f"{pin}/{tier}", pin]
    else:
        if routing_strategy == "lowest-cost":
            provider = {"allow_fallbacks": True, "sort": "price"}
        elif routing_strategy == "highest-throughput":
            provider = {"allow_fallbacks": True, "sort": "throughput"}
        if "hosts" not in relaxed:
            if OPENROUTER_QUANTIZATIONS:
                provider["quantizations"] = list(OPENROUTER_QUANTIZATIONS)
            if OPENROUTER_IGNORE_PROVIDERS:
                provider["ignore"] = list(OPENROUTER_IGNORE_PROVIDERS)
    if OPENROUTER_REQUIRE_PARAMETERS and has_schema and "require_parameters" not in relaxed:
        provider["require_parameters"] = True
    return provider


def _slugify(name: str) -> str:
    return "-".join(name.strip().lower().replace("_", " ").split())


# OpenRouter display names whose slug isn't the name slugified. Vertex reports itself as "Google".
_DISPLAY_NAME_SLUGS = {"google": "google-vertex"}


def served_by_pin(pin: str, upstream_provider: str) -> bool:
    """Whether OpenRouter's reported host (a display name, "Google AI Studio") is the pinned slug.

    Compared on the slug's base (``google-vertex/us-east5`` -> ``google-vertex``). An empty report
    is not a mismatch: there is nothing to compare.
    """
    if not upstream_provider:
        return True
    served = _slugify(upstream_provider)
    served = _DISPLAY_NAME_SLUGS.get(served, served)
    return served == pin.split("/", 1)[0].strip().lower()
