"""Models the provider no longer serves, as the backend's model sync found them.

The worker's catalog refresh publishes the live model IDs (``catalog_refresh.LIVE_MODELS_KEY``).
The backend checks every model the owner has selected against them and publishes those that are
missing under ``RETIRED_KEY``: ``{provider: {model: {"missingSince": iso, "retiredAt": iso|null}}}``.
Custom model IDs are never listed, since a model can be served without being in the public catalog.

A chain of models (a stage's primary, then its fallback list) skips a listed model while a later
one is left to try: asking a retired model costs a 404 and the routing-relax retries behind it
for nothing. A chain whose every model is listed keeps its first, because the catalog could be
wrong and asking is the only way to find out.
"""

from __future__ import annotations

import json
import threading
import time

from worker.config import logger

RETIRED_KEY = "system:providers:retired"
#: How long a read of ``RETIRED_KEY`` is reused. Model sync runs daily; a minute is fresh enough.
CACHE_SECONDS = 60.0

_lock = threading.Lock()
_cache: dict[str, set[str]] = {}
_read_at = float("-inf")


def _load() -> dict[str, set[str]]:
    from worker.config import redis_client

    try:
        raw = redis_client.get(RETIRED_KEY)
    except Exception as e:
        logger.warning(f"Could not read {RETIRED_KEY} from Redis: {e}")
        return {}
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning(f"{RETIRED_KEY} in Redis is not JSON; no model is treated as retired")
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {
        str(provider).strip().lower(): {str(model).strip() for model in models}
        for provider, models in parsed.items()
        if isinstance(models, dict | list)
    }


def retired_models() -> dict[str, set[str]]:
    """``{provider: {model IDs}}`` the backend found missing from the provider's live catalog."""
    global _cache, _read_at
    with _lock:
        if time.monotonic() - _read_at >= CACHE_SECONDS:
            _cache = _load()
            _read_at = time.monotonic()
        return _cache


def reset_cache() -> None:
    """Forget the cached read (tests, and anything that just wrote the key)."""
    global _read_at
    with _lock:
        _read_at = float("-inf")


def is_retired(provider: str | None, model: str | None) -> bool:
    if not provider or not model:
        return False
    return model.strip() in retired_models().get(provider.strip().lower(), set())


def live_chain(provider: str | None, chain: list[str], *, stage: str, req_prefix: str = "") -> list[str]:
    """``chain`` without its retired models, as long as one model is left; else its first model.

    Order is kept, and so is a blank entry (it stands for the provider's default model, which
    the caller resolves). Each skip is logged once per call.
    """
    kept = [model for model in chain if not is_retired(provider, model)]
    skipped = [model for model in chain if model not in kept]
    if not skipped:
        return list(chain)
    if not kept:
        logger.warning(
            f"{req_prefix}{stage}: every model in the chain is retired by {provider} "
            f"({', '.join(skipped)}); asking {chain[0]} anyway, since nothing else is configured"
        )
        return list(chain[:1])
    for model in skipped:
        logger.warning(f"{req_prefix}{stage}: skipping {model}, which {provider} no longer serves (model sync)")
    return kept


def without_retired(provider: str | None, models: list[str]) -> list[str]:
    """``models`` with every retired one removed, even if none is left (for alternates lists)."""
    return [model for model in models if not is_retired(provider, model)]
