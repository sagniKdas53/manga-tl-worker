"""A scripted translator for region-redo tests.

A manual redo goes through the refusal ladder, which calls ``translate_batch_llm`` (one contextual
request) and ``translate_bare`` (one region, no context). This stands in for both, records every
request as ``(model, mode, context_str)`` and answers from a plan keyed by ``(model, mode)``.

``providers`` holds the provider of each request, in the same order. A plan value is a
translation string, ``REFUSE`` (a structured refusal with ``reason``), ``TIMEOUT``
or a callable ``(outcome) -> reply`` for anything else. An unplanned request times out, so a test
that asserts the request list catches it without the ladder swallowing an exception.
"""

import json
from contextlib import contextmanager
from unittest.mock import patch

from worker.services.call_outcome import OPERATIONAL, CallOutcome

REFUSE = "__refuse__"
TIMEOUT = "__timeout__"


class RedoModels:
    def __init__(self, plan, *, reason="fixture decline"):
        self.plan = dict(plan)
        self.reason = reason
        self.calls: list[tuple[str, str, str]] = []
        self.providers: list[str | None] = []

    def _answer(self, model, mode, region_ids, outcome, context_str):
        self.calls.append((model, mode, context_str))
        what = self.plan.get((model, mode), TIMEOUT)
        if callable(what):
            return what(outcome)
        if what == TIMEOUT:
            outcome["call"] = CallOutcome(OPERATIONAL, cause="deadline", model=model, dispatched=True)
            return None
        if what == REFUSE:
            items = [
                {"id": rid, "translation": "", "refused": True, "refusalReason": self.reason} for rid in region_ids
            ]
        else:
            items = [{"id": rid, "translation": what} for rid in region_ids]
        outcome["call"] = CallOutcome("produced", model=model, dispatched=True)
        return json.dumps({"translations": items})

    def batch(self, regions, context_str="", response_schema=None, **kwargs):
        outcome = kwargs.get("last_outcome")
        outcome = {} if outcome is None else outcome
        self.last_batch_kwargs = kwargs
        self.providers.append(kwargs.get("provider"))
        return self._answer(kwargs.get("llm_model"), "full", [r["id"] for r in regions], outcome, context_str)

    def bare(self, region_id, text, **kwargs):
        outcome = kwargs.get("outcome")
        outcome = {} if outcome is None else outcome
        self.last_bare_kwargs = kwargs
        self.providers.append(kwargs.get("provider"))
        return self._answer(kwargs.get("model"), "bare", [region_id], outcome, "")

    @property
    def asked(self):
        """``(model, mode)`` per request, in order."""
        return [(model, mode) for model, mode, _ in self.calls]


@contextmanager
def scripted_redo(plan, **kwargs):
    models = RedoModels(plan, **kwargs)
    with (
        patch("worker.handlers.redo.translate_batch_llm", side_effect=models.batch),
        patch("worker.handlers.redo.translate_bare", side_effect=models.bare),
        patch("worker.services.translation_recovery.is_provider_auth_parked", return_value=False),
    ):
        yield models
