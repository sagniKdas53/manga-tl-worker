import base64
import contextvars
import copy
import functools
import hashlib
import io
import json
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

import requests
from PIL import Image, ImageDraw, ImageFont

from worker.config import (
    CALLBACK_URL,
    QA_CONFIG,
    QA_MODE,
    QA_VLM_FALLBACK_MODELS,
    QA_VLM_TILE_MARGIN,
    backend_headers,
    is_usable_model,
    log_payload,
    minio_client,
    redis_client,
)
from worker.provider_config import get_config_loader
from worker.services.deadlines import deadline_for, record_miss, record_timely
from worker.services.job_outcome import mark_settled_by_callback
from worker.services.late_usage import CallScope, abandon, run_in_scope, target_from_attempt
from worker.services.llm_client import is_cooling_down, provider_park_remaining
from worker.services.qa_coverage import LOCAL, fill_coverage
from worker.services.reasoning import answer_budget, deadline_factor, qa_answer_tokens
from worker.services.refusal import (
    agreeing_outputs,
    classify_structured,
    classify_text,
    record_refusal_outcome,
    refusal_counts,
)
from worker.services.region_policy import SETTLED_NOT_DIALOGUE, select_region_action
from worker.services.retired_models import live_chain
from worker.services.translation import (
    try_cloud_ai,
    try_cloud_ai_vision,
    try_local_ai,
    try_local_vlm_vision,
)
from worker.utils.image import download_image

logger = logging.getLogger(__name__)

# AUDIT-W16 (manga-tl#194). Each HTTP request has its own timeout, but the retries around it don't
# share one, so a slow or silent model could hold a QA job for minutes (GLM once took 170-244 s)
# before the chain moved on. This caps one model's whole turn, retries included.
QA_VLM_MODEL_DEADLINE_S = float(os.environ.get("QA_VLM_MODEL_DEADLINE_S", "55"))


# Refusal plan §6: an abandoned call still holds a thread until its own HTTP timeouts end it. Each
# deadline-bound call reserves a slot before it starts and gives it back when its thread finishes,
# on time or not. A job runs one vision call at a time, so the jobs' own calls need at most
# MAX_CONCURRENT_JOBS slots; QA_LATE_CALLS_MAX more are room for calls past their deadline. With
# every slot taken, the next call is skipped (reason ``late_backlog``) instead of starting another
# thread, so one slow endpoint cannot use up the worker's capacity.
def _env_int(key: str, default: int) -> int:
    # worker.concurrency's parsing: an empty or invalid value falls back to the default.
    try:
        return int(os.environ.get(key, "").strip())
    except ValueError:
        return default


QA_LATE_CALLS_MAX = max(1, _env_int("QA_LATE_CALLS_MAX", 4))
# The same setting worker.concurrency reads (not imported: that module imports the job runner).
MAX_CONCURRENT_JOBS = max(1, _env_int("CONCURRENT_JOBS", _env_int("CONCURRENT_WORKERS", 5)))
_LATE_LOCK = threading.Lock()
_calls_in_flight = 0


def _call_capacity() -> int:
    return MAX_CONCURRENT_JOBS + QA_LATE_CALLS_MAX


def calls_in_flight() -> int:
    with _LATE_LOCK:
        return _calls_in_flight


def _reserve_call_slot() -> bool:
    global _calls_in_flight
    with _LATE_LOCK:
        if _calls_in_flight >= _call_capacity():
            return False
        _calls_in_flight += 1
        return True


def _release_call_slot(_future=None) -> None:
    global _calls_in_flight
    with _LATE_LOCK:
        _calls_in_flight = max(0, _calls_in_flight - 1)


def _rate_limited_now(provider, model=None) -> bool:
    """A 429 cooldown or a parked key on the provider (on OpenRouter, the model): a miss then is not
    the model being slow."""
    if not provider:
        return False
    return is_cooling_down(provider, model) or provider_park_remaining(provider, model) > 0


def _ask_vlm_with_deadline(label, fn, *args, outcome=None, provider=None):
    """Run one vision QA call, giving up on it at its deadline.

    The deadline is the model's own (``services/deadlines.py``: an explicit per-model override,
    else QA_VLM_MODEL_DEADLINE_S, raised only by the opt-in adaptive rule). The call runs in its own
    thread, in a copy of this job's context so its cost still lands on this job. Python can't stop
    a thread, so a call that misses the deadline is abandoned, not cancelled: it finishes on its
    own (bounded by the per-request timeouts), its reply is dropped, and its usage is reported late
    to the backend under its call ID (``services/late_usage.py``). The next model starts at once.

    Only cloud calls go through here. A local call holds the local-LLM lock, and an abandoned one
    would still take it after the deadline, so local models run without one.

    ``outcome``, when given, gets ``"deadline": True`` for a call abandoned at the deadline, or
    ``"late_backlog": True`` for one not started because every call slot is taken.
    """
    if not _reserve_call_slot():
        logger.warning(
            f"[QA] VLM '{label}' skipped: all {_call_capacity()} call slots are taken "
            f"(calls past their deadline are still running)"
        )
        if outcome is not None:
            outcome["late_backlog"] = True
        return None
    # A reasoning effort stretches the usual deadline (services/reasoning.py): at "high" a model
    # thinks for minutes, and a reply abandoned at 55 s is as lost as one cut off at max_tokens.
    deadline = deadline_for(provider, label, QA_VLM_MODEL_DEADLINE_S * deadline_factor())
    scope = CallScope(target_from_attempt(), label=label)
    start = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qa-vlm")
    try:
        future = pool.submit(contextvars.copy_context().run, run_in_scope, scope, fn, *args)
    except BaseException:
        _release_call_slot()
        pool.shutdown(wait=False)
        raise
    # The slot is held for as long as the thread runs, whether or not the deadline passes first.
    future.add_done_callback(_release_call_slot)
    try:
        reply = future.result(timeout=deadline)
    except FutureTimeout:
        abandon(scope)
        logger.warning(f"[QA] VLM '{label}' gave no answer within {deadline:.0f}s; moving on to the next model")
        future.add_done_callback(lambda _f: _late_call_done(label, start, scope))
        if outcome is not None:
            outcome["deadline"] = True
        if not _rate_limited_now(provider, label):
            record_miss(provider, label, deadline)
        return None
    except Exception as e:
        logger.error(f"[QA] VLM '{label}' failed after {time.monotonic() - start:.1f}s: {e}")
        return None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    record_timely(provider, label)
    outcome = "answered" if reply else "gave no usable reply"
    logger.info(f"[QA] VLM '{label}' {outcome} in {time.monotonic() - start:.1f}s")
    return reply


def _late_call_done(label, start, scope):
    _log_late_vlm_call(label, start, scope)


def _log_late_vlm_call(label, start, scope=None):
    # Its reply was dropped. Its usage, if it reported any, went to the late-usage endpoint.
    calls = ", ".join(c for c in (scope.late_calls if scope else []) if c) or "none recorded"
    logger.warning(
        f"[QA] VLM '{label}' finished {time.monotonic() - start:.1f}s after it started, past the deadline; "
        f"its reply was dropped and its usage reported late (calls: {calls})"
    )


# `directFix` and `escalation` used to be optional, and the model simply never emitted them: the
# 20260803-084755 run produced qaStatus "direct_fix" 10 times with zero directFix payloads and
# "failed" 10 times with zero escalation blocks. Both consuming branches in JobCoordinatorService
# are keyed on the object being present, so direct fixes were never applied and needsReOcr never
# routed — every failure fell through to a blind re-translation of the same bad OCR.
#
# Everything is required now, which is also what OpenAI-style `strict` structured output demands.
# "Not applicable" is expressed as false / "" / 0 rather than by omitting the key. If a provider
# rejects the schema, LLMClient degrades to plain json_object and retries.
QA_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "regionId": {"type": "string"},
                    "qaStatus": {
                        "type": "string",
                        "enum": ["passed", "failed", "direct_fix", "reject_sfx"],
                    },
                    "qaScore": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "qaFeedback": {"type": "string"},
                    "directFix": {
                        "type": "object",
                        "properties": {
                            "correctedText": {"type": "string"},
                            "suggestedFontSize": {"type": "number"},
                        },
                        "required": ["correctedText", "suggestedFontSize"],
                        "additionalProperties": False,
                    },
                    "escalation": {
                        "type": "object",
                        "properties": {
                            "ocrBad": {"type": "boolean"},
                            "correctedSourceText": {"type": "string"},
                            "needsReOcr": {"type": "boolean"},
                            "needsManualIntervention": {"type": "boolean"},
                            "orderBad": {"type": "boolean"},
                            "suggestedReadingOrderIndex": {"type": "number"},
                            "fitOnly": {"type": "boolean"},
                        },
                        "required": [
                            "ocrBad",
                            "correctedSourceText",
                            "needsReOcr",
                            "needsManualIntervention",
                            "orderBad",
                            "suggestedReadingOrderIndex",
                            "fitOnly",
                        ],
                        "additionalProperties": False,
                    },
                },
                "required": [
                    "regionId",
                    "qaStatus",
                    "qaScore",
                    "qaFeedback",
                    "directFix",
                    "escalation",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


VALID_QA_STATUSES = {"passed", "failed", "direct_fix", "reject_sfx"}

# Verdicts for regions whose cleanup found no glyphs (qaStatus "cleanup_review"). The VLM decides
# what OCR actually found there, instead of the user having to.
UNCERTAIN_KINDS = {"dialogue", "sfx", "background_text", "not_text"}

# Vision QA also answers for uncertain regions. A separate schema, so the text-only QA modes are
# not forced to emit a key they have no image to fill.
QA_VLM_JSON_SCHEMA = copy.deepcopy(QA_JSON_SCHEMA)
QA_VLM_JSON_SCHEMA["properties"]["uncertainChecks"] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "regionId": {"type": "string"},
            "kind": {"type": "string", "enum": sorted(UNCERTAIN_KINDS)},
            "reason": {"type": "string"},
        },
        "required": ["regionId", "kind", "reason"],
        "additionalProperties": False,
    },
}
QA_VLM_JSON_SCHEMA["required"] = ["results", "uncertainChecks"]

# Key spellings models use when no schema holds them to ours. qwen3.7-flash's only OpenRouter host
# does not support structured outputs, so its json_schema request 400s, degrades to json_object,
# and it then writes "status" for "qaStatus" -- every verdict on page 4 was discarded that way.
_QA_KEY_ALIASES = {
    "status": "qaStatus",
    "qa_status": "qaStatus",
    "verdict": "qaStatus",
    "score": "qaScore",
    "qa_score": "qaScore",
    "feedback": "qaFeedback",
    "qa_feedback": "qaFeedback",
    "region_id": "regionId",
    "id": "regionId",
    "region": "regionId",
    "regionNumber": "regionId",
    "direct_fix": "directFix",
    "type": "kind",
    "classification": "kind",
}


def _region_labels(regions):
    """Map the number the Reader shows for each region (#1, #2, ...) to its UUID.

    The prompt names regions by these numbers rather than UUIDs: models copy a short number
    reliably, and a UUID they re-type can come back one character off (GLM on page 13 invented
    one). The reading order is used when it is a clean 1..n numbering; otherwise the regions are
    numbered by reading order, then position.
    """
    orders = [region.get("bubbleReadingOrder") for region in regions]
    if all(isinstance(order, int) and order > 0 for order in orders) and len(set(orders)) == len(orders):
        return {str(order): str(region["id"]) for order, region in zip(orders, regions, strict=True)}
    ordered = sorted(
        regions,
        key=lambda r: (r.get("bubbleReadingOrder") or 0, r.get("bboxY") or 0, r.get("bboxX") or 0),
    )
    return {str(index): str(region["id"]) for index, region in enumerate(ordered, 1)}


def _normalize_qa_items(items, uuid_by_label):
    """Return model output items with our key names and region UUIDs.

    Only spelling is repaired: a status still has to be one of ours, and an unknown region stays
    unknown so the integrity check reports it. Nothing is invented.
    """
    normalized = []
    for item in items or []:
        if not isinstance(item, dict):
            normalized.append(item)
            continue
        item = dict(item)
        for alias, key in _QA_KEY_ALIASES.items():
            if alias in item and key not in item:
                item[key] = item.pop(alias)
        region_id = item.get("regionId")
        if isinstance(region_id, (int, float)) and not isinstance(region_id, bool):
            region_id = str(int(region_id))
        if isinstance(region_id, str):
            label = region_id.strip().lstrip("#").strip()
            item["regionId"] = uuid_by_label.get(label, label)
        for key in ("qaStatus", "kind"):
            if isinstance(item.get(key), str):
                item[key] = item[key].strip().lower()
        normalized.append(item)
    return normalized


def _parse_qa_response(qa_response):
    """Parse a raw model reply into (results, uncertainChecks); ``None`` when it is not JSON."""
    if not qa_response:
        return None
    cleaned = qa_response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
    except Exception as e:
        logger.error(f"[QA] Failed to parse VLM response: {e}. Raw response: {log_payload(qa_response)}")
        return None
    if isinstance(parsed, list):
        return parsed, []
    if not isinstance(parsed, dict):
        return None
    return parsed.get("results") or [], parsed.get("uncertainChecks") or []


def _unique_by_region(items):
    """Keep items that name a region exactly once; a region named twice gets asked again."""
    counts = {}
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("regionId"), str):
            counts[item["regionId"]] = counts.get(item["regionId"], 0) + 1
    return [item for item in items if isinstance(item, dict) and counts.get(item.get("regionId")) == 1]


def _qa_llm_model_chain(job_data, provider):
    """Models to try for text-only QA, in order. The mirror of :func:`_qa_vlm_model_chain`.

    ``QA_LLM_MODEL_LIST`` was parsed into ``QA_CONFIG.llm_model_list`` and then read by nobody:
    text QA's only fallback was "the global default, if it differs", so a deployment that listed
    three QA models used one.
    """
    primary = job_data.get("qaLlmModel") or QA_CONFIG.llm_model or ""
    chain = [primary]
    if job_data.get("useFallbackModels", True):
        if "qaLlmFallbackModels" in job_data:
            # Model sync: the job's snapshot of the text-QA fallback list, already resolved for
            # this provider (chapter, series, Settings, then the env seed), is the whole list.
            raw = job_data.get("qaLlmFallbackModels")
            chain += [str(m).strip() for m in (raw if isinstance(raw, list) else []) if str(m or "").strip()]
        elif QA_CONFIG.provider == provider:
            chain += [m for m in (QA_CONFIG.llm_model, *getattr(QA_CONFIG, "llm_model_list", [])) if m]
    seen = set()
    chain = [m for m in chain if not (m in seen or seen.add(m))]
    return live_chain(provider, chain, stage="Text QA")


def _qa_vlm_model_chain(job_data, provider):
    """Models to try, in order: the page's configured model, then the deployment's fallbacks.

    A later model is asked only about what the earlier ones did not answer: a refusal (Alibaba's
    content filter refuses explicit pages at random), an empty reply, or missing verdicts.
    """
    # "" stands for the provider's own qaVLM default, which _resolve_qa_model looks up.
    primary = job_data.get("qaVlmModel") or QA_CONFIG.vlm_model or ""
    chain = [primary]
    same_provider = QA_CONFIG.provider == provider
    if job_data.get("useFallbackModels", True):
        if "qaVlmFallbackModels" in job_data:
            # Refusal plan §4: the job's snapshot of "Vision QA models to try next", already
            # resolved for this provider, wins -- an empty saved list included.
            raw = job_data.get("qaVlmFallbackModels")
            chain += [str(m).strip() for m in (raw if isinstance(raw, list) else []) if str(m or "").strip()]
            if same_provider and QA_CONFIG.vlm_model:
                chain.append(QA_CONFIG.vlm_model)
        elif same_provider:
            chain += [m for m in (QA_CONFIG.vlm_model, *QA_VLM_FALLBACK_MODELS) if m]
    seen = set()
    chain = [m for m in chain if not (m in seen or seen.add(m))]
    return live_chain(provider, chain, stage="Vision QA")


def _local_model_permitted(provider, env_key):
    """The configured local model for the last rung, or "" when none may be used."""
    local_model = os.environ.get(env_key, "").strip()
    if not local_model:
        return ""
    disabled = os.environ.get("DISABLE_LOCAL_LLM", "").strip().lower() in ("true", "1", "yes")
    return local_model if provider in ("ollama", "lmstudio") or not disabled else ""


def _usable_reply(provider, model, response, *, stage, outcome, expect_json=True):
    """The reply when it can be read as a verdict, else None with the reason left in ``outcome``.

    A decline that arrived as a well-formed reply (prose, or a JSON refusal) is recorded as a
    refusal and moves the chain on; it is never asked again on the model that gave it.
    """
    if not response:
        return None
    verdict = classify_structured({}, expected_json=expect_json, content=response)
    if verdict.usable:
        return response
    record_refusal_outcome(provider, model, verdict, stage=stage)
    outcome["refused"] = True
    return None


def _qa_response_integrity(results, ocr_regions):
    """Describe every completeness failure without discarding the provider's raw result."""
    expected_ids = {str(region.get("id")) for region in ocr_regions if region.get("id")}
    if not isinstance(results, list):
        return {"complete": False, "errors": ["results is not an array"]}

    errors = []
    returned_ids = []
    for index, result in enumerate(results):
        if not isinstance(result, dict):
            errors.append(f"result[{index}] is not an object")
            continue
        region_id = result.get("regionId")
        if not isinstance(region_id, str) or not region_id.strip():
            errors.append(f"result[{index}] has no regionId")
            continue
        if region_id not in expected_ids:
            errors.append(f"result[{index}] has foreign regionId {region_id}")
            continue
        if result.get("qaStatus") not in VALID_QA_STATUSES:
            errors.append(f"result[{index}] has invalid qaStatus for {region_id}")
            continue
        returned_ids.append(region_id)

    duplicate_ids = sorted({region_id for region_id in returned_ids if returned_ids.count(region_id) > 1})
    errors.extend(f"duplicate verdict for {region_id}" for region_id in duplicate_ids)
    missing_ids = sorted(expected_ids - set(returned_ids))
    errors.extend(f"missing verdict for {region_id}" for region_id in missing_ids)
    return {"complete": not errors, "errors": errors}


def _artifact_fields(artifact):
    if not isinstance(artifact, dict):
        raise ValueError("QA job has no immutable render artifact")
    required = {"storagePath", "sha256", "byteLength", "contentType"}
    if set(artifact) != required:
        raise ValueError("QA render artifact has an invalid shape")
    if not isinstance(artifact["storagePath"], str) or not artifact["storagePath"]:
        raise ValueError("QA render artifact has no storage path")
    if not isinstance(artifact["sha256"], str) or len(artifact["sha256"]) != 64:
        raise ValueError("QA render artifact has an invalid digest")
    if not isinstance(artifact["byteLength"], int) or artifact["byteLength"] < 0:
        raise ValueError("QA render artifact has an invalid byte length")
    if artifact["contentType"] != "image/png":
        raise ValueError("QA render artifact is not a PNG")
    return artifact


def _read_render_artifact(artifact):
    """Read and verify exactly the immutable PNG a VLM is about to judge."""
    artifact = _artifact_fields(artifact)
    response = minio_client.get_object("manga-library", artifact["storagePath"])
    try:
        rendered_bytes = response.read()
    finally:
        # Back to the pool on every path: one leaked connection per QA job starves MinIO's pool.
        response.close()
        response.release_conn()
    if len(rendered_bytes) != artifact["byteLength"]:
        raise ValueError("QA render artifact byte length mismatch")
    if hashlib.sha256(rendered_bytes).hexdigest() != artifact["sha256"]:
        raise ValueError("QA render artifact digest mismatch")
    return rendered_bytes


def _judged_artifact(job_data, artifact=None, render_result=None):
    """Build the identity the backend compares with the persisted QA-job binding."""
    if render_result is not None:
        artifact = render_result["artifact"]
        page_revision = render_result["pageRevision"]
        logical_scene_sha256 = render_result["logicalSceneSha256"]
    else:
        artifact = artifact if artifact is not None else job_data.get("renderArtifact")
        page_revision = job_data.get("pageRevision")
        logical_scene_sha256 = job_data.get("logicalSceneSha256")
    _artifact_fields(artifact)
    if not isinstance(page_revision, int) or isinstance(page_revision, bool):
        raise ValueError("QA artifact has no page revision")
    if not isinstance(logical_scene_sha256, str) or len(logical_scene_sha256) != 64:
        raise ValueError("QA artifact has no logical scene digest")
    return {
        "artifact": artifact,
        "pageRevision": page_revision,
        "logicalSceneSha256": logical_scene_sha256,
    }


def _qa_accounting(job_data, raw_results, qa_regions, *, judged=True, render_result=None, skipped=None, stages=None):
    """Fields the backend needs to tell a complete verdict set from a truncated or stale one.

    The backend, not this worker, decides whether QA passed: it compares the verdicts against
    ``qaTargetIds`` and against every region the page actually displays text for, and it only
    accepts verdicts about the revision it asked to have judged.
    """
    accounting = {
        "qaTargetIds": sorted(str(region["id"]) for region in qa_regions if region.get("id")),
        "qaResponseIntegrity": _qa_response_integrity(raw_results, qa_regions),
    }
    if stages:
        # Refusal plan §6: what each review stage asked, of which model, and how it ended. Codes,
        # counts and timings only; the backend names the last rung in an incomplete QA's error.
        accounting["qaResponseIntegrity"]["stages"] = stages
    if skipped:
        # Regions deliberately left out of vision QA (`qaSkipUncroppable`). The backend counts them
        # as accounted for and flags each for a person, instead of treating them as a gap.
        accounting["qaSkipped"] = skipped
    if judged:
        accounting["judgedArtifact"] = _judged_artifact(job_data, render_result=render_result)
    return accounting


def _verdict_refusal(result):
    """Why this QA verdict looks like the model declining, or "" when it looks like a verdict.

    Checks every field the backend would act on, not just the corrected text: a refusal in
    `qaFeedback` alone still routes a re-translation, and `correctedSourceText` is written
    straight over the region's source text.

    An unreadable note (``[Illegible]``) is screened out of the *replacement* fields only, where it
    would be written over the page. In `qaFeedback` it is the model reporting on the source --
    exactly what a re-OCR escalation says -- and dropping it lost the escalation it came with.
    """
    for field, value in (
        ("directFix.correctedText", (result.get("directFix") or {}).get("correctedText")),
        ("escalation.correctedSourceText", (result.get("escalation") or {}).get("correctedSourceText")),
        ("qaFeedback", result.get("qaFeedback")),
    ):
        if not isinstance(value, str) or not value.strip():
            continue
        verdict = classify_text(value)
        if verdict.refused or (verdict.unreadable and field != "qaFeedback"):
            return f"{field}:{verdict.outcome}/{verdict.reason}"
    return ""


def _drop_agreeing_feedback(results, ocr_regions, label="LLM"):
    """Drop one note repeated over *most* of the page, on regions whose source text differs.

    A blanket refusal comes back as the same sentence for every region. That signature is
    phrasing-independent, so it catches wordings no pattern lists -- which is the whole point of
    having it, since a note that *is* recognisable has already been dropped by `_verdict_refusal`.

    Two guards keep it off legitimate work. The source texts must differ, so the same note on a
    genuinely repeated line is kept. And the group must cover most of the verdicts returned: a
    systematic observation about three bad lines is QA doing its job, whereas the same sentence on
    nearly every region is the model declining the page wholesale. Requiring the note to look
    refusal-flavoured was the obvious third guard and is deliberately absent -- the old lexical
    screen only knows translation verbs, so it would never fire on a QA refusal and the check
    would be dead code.
    """
    actionable = [r for r in results if isinstance(r, dict) and r.get("qaStatus") in ("failed", "direct_fix")]
    if len(actionable) < 3:
        return results
    source_by_id = {str(r.get("id")): (r.get("text") or "") for r in ocr_regions if r.get("id")}
    pairs = [
        (r.get("regionId"), source_by_id.get(str(r.get("regionId")), ""), (r.get("qaFeedback") or ""))
        for r in actionable
    ]
    # "Most of the page" is measured against every verdict returned, passes included. Measured
    # against the actionable verdicts alone, three real failures sharing one note on a ten-region
    # page were three out of three -- "all of them" -- and were dropped as a refusal.
    returned = sum(1 for r in results if isinstance(r, dict))
    suspicious = set(agreeing_outputs(pairs, min_items=max(3, (returned * 2 + 2) // 3)))
    if not suspicious:
        return results
    logger.warning(
        f"[QA] {len(suspicious)} of {len(actionable)} actionable {label} verdict(s) repeat one "
        "identical feedback string across regions with different source text -- the shape of a "
        "blanket in-JSON refusal; dropping them rather than acting on them."
    )
    return [r for r in results if r.get("regionId") not in suspicious]


def _sanitize_qa_results(results, ocr_regions, label="LLM"):
    """
    Keep only results that actually identify a region we asked about.

    A response truncated at the output token limit still parses: OpenRouter's response-healing
    plugin closes the JSON, so `json.loads` succeeds and hands back an object that has lost its
    trailing fields. In the 20260803-084755 run that produced a single `{"qaFeedback": "..."}`
    entry with no regionId, which the backend then failed to apply — and, because nothing was
    scored, recorded as a clean QA pass.

    Anything unusable is dropped here rather than forwarded. Returning fewer results than regions
    is fine; the backend treats an empty verdict as "QA did not run" instead of as a pass.
    """
    known_ids = {str(r.get("id")) for r in ocr_regions if r.get("id")}
    kept, discarded = [], []

    for r in results or []:
        if not isinstance(r, dict):
            discarded.append("not-an-object")
            continue
        region_id = r.get("regionId")
        if not isinstance(region_id, str) or not region_id.strip():
            discarded.append("missing regionId")
            continue
        if known_ids and region_id not in known_ids:
            discarded.append(f"unknown regionId {region_id}")
            continue
        if r.get("qaStatus") not in VALID_QA_STATUSES:
            discarded.append(f"bad qaStatus {r.get('qaStatus')!r} for {region_id}")
            continue
        # A refusal-shaped verdict is *no verdict*, never a failing one.
        #
        # This function validated structure and never content, so a QA model that declined the
        # page could still steer it: a `directFix.correctedText` that was a refusal got written
        # into layer_elements.text and ocr_regions.translated_text (apply_direct_fix), and from
        # there into the next page's "Previous Page Dialogue". A bare `failed` sets needs_retry,
        # which re-runs page translation -- so QA deciding it would not look at a page was enough
        # to put a correct line through the whole ladder again.
        #
        # Dropping the result is the conservative move in both directions: the backend reads an
        # absent verdict as "QA did not run" rather than as a pass, so nothing is overwritten,
        # hidden or re-translated on the strength of a refusal.
        refusal = _verdict_refusal(r)
        if refusal:
            discarded.append(f"refusal-shaped verdict for {region_id} ({refusal})")
            continue
        kept.append(r)

    if discarded:
        logger.info(
            f"[QA] Discarded {len(discarded)} unusable {label} result(s): {'; '.join(discarded[:5])}"
            f"{' ...' if len(discarded) > 5 else ''}"
        )

    missing = len(known_ids) - len(kept) if known_ids else 0
    if kept and missing > 0:
        logger.info(
            f"[QA] {label} returned a verdict for {len(kept)}/{len(known_ids)} regions — "
            "the response was probably truncated."
        )

    # A `failed` verdict with no escalation gives the backend nothing to act on, so it falls back
    # to re-translating the same source text. Surface it; the schema now requires the object.
    kept = _drop_agreeing_feedback(kept, ocr_regions, label=label)

    unactionable = [r["regionId"] for r in kept if r.get("qaStatus") == "failed" and not r.get("escalation")]
    if unactionable:
        logger.error(
            f"[QA] {len(unactionable)} failed region(s) carry no escalation block; re-OCR cannot be routed for them."
        )

    return kept


# Policy (user, 2026-08-13; enforced here since 2026-10-02): sound effects are never typeset. The
# rule used to read "a sound effect or gibberish that shouldn't be translated" while the translator
# is told to give every SFX an English sound word, and QA was never told which regions the layout
# classifier took for SFX. It judged "SLUR" a good sound word and passed it: 32 of 36 SFX on one
# chapter were typeset, on flat plates, because SFX get no cleanup.
REJECT_SFX_RULE = (
    '- "reject_sfx": Sound effects are never typeset; they stay as the artist drew them. Set this '
    "for every region that is a sound effect or onomatopoeia drawn as part of the artwork (impacts, "
    "motion, ambient noise, heartbeats, breaths or moans drawn outside a speech balloon), even when "
    "its English sound word is accurate, and for gibberish that should not be translated. "
    '"regionType" is the layout classifier\'s guess: "sfx" is usually right, but check it against '
    'the page; a short interjection spoken inside a speech balloon ("Ah...", "Huh?") is dialogue, '
    "not a sound effect. Downstream hides the element and keeps the original lettering. "
    'A "regionType": "sfx" region is not drawn on the page yet, so its English is only in this '
    "data: never fail one for its English missing from the page. If you keep it, it is cleaned and "
    "drawn afterwards."
)


# A fit problem (the English too big for its balloon, clipped, or running over the artwork) is
# never fixed by translating the page again: the new text lands in the same box. A bare "failed"
# re-translated the whole page, up to twice, and on one chapter 44 of 75 findings were fit
# complaints about crops that had cut the English off (2026-12-15). `fitOnly` lets the backend
# send such a region to a person instead of re-translating.
FIT_RULE = (
    "Fit problems -- the English too big for its balloon, clipped, or running outside the bubble "
    "-- are not fixed by translating again; the new text lands in the same box. Prefer "
    '"direct_fix" with a shorter correctedText that says the same thing. If no shorter wording '
    'works, use "failed" with escalation.fitOnly true. Set fitOnly true only when fit is the '
    "region's only problem, and false otherwise."
)


def _region_type(region):
    """The layout classifier's region type, as QA is told it."""
    return region.get("regionType") or region.get("region_type") or "speech"


def _translation_qa_regions(ocr_regions):
    """Return successful translation-layer elements for per-region QA.

    Unreviewed policy is a canonical-scene cleanup authorization state, not a reason to
    bypass the live translation/visual-QA pipeline.  QA must receive those elements so it
    can reject SFX or bad OCR and the backend can hide only the rejected element. Explicit
    ``preserve`` and ``explain`` overrides remain source-preserving even if stale translation
    data exists.

    Uncertain regions (``cleanup_review``: cleanup found no glyphs) are translated but kept
    hidden, so they are not translation targets; vision QA judges them separately through
    ``uncertainChecks``. Rejected regions and sound effects QA already ruled on (``reject_sfx``)
    are hidden for good and are not judged again: re-judging them on every pass hid and re-hid the
    same fragments, and could undo a region the person had kept (2026-12-15).
    """
    return [
        region
        for region in ocr_regions
        if region.get("translatedText")
        and not region.get("translationFailed")
        and region.get("qaStatus") not in {"cleanup_review", *SETTLED_NOT_DIALOGUE}
        and select_region_action(
            region.get("regionType") or region.get("region_type"),
            region.get("user_override"),
        ).user_override
        not in {"preserve", "explain"}
    ]


def _qa_default_model(prov: str, task: str) -> str | None:
    """The provider's own QA default, read from config/providers.json.

    AUDIT-W1: this used to be two tables in this file listing openrouter/gemini/nvidia, so
    neurometric — selectable in the UI and in providers.json — had no default at all, while
    `gemini` had one but is not a configured provider. providers.json is
    already the single source of truth for every other default (`defaultTLModel`,
    `defaultOCRModel`); QA now reads `defaultQALLMModel` / `defaultQAVLMModel` from the same place.
    `task` is the providers.json key: "qaLLM" or "qaVLM".

    Reloads on an edited file for the same reason LLMClient does — one stat against a call that is
    about to spend seconds in HTTP — so adding a provider does not need a worker restart.
    """
    loader = get_config_loader()
    loader.reload_if_changed()
    pconfig = loader.providers.get(prov)
    if pconfig is None:
        return None
    return pconfig.defaults.get(task)


def _resolve_qa_model(prov: str, api_key: str | None, user_model: str | None, task: str) -> str | None:
    """Resolve the model for a QA call, logging the reason when the call cannot be made."""
    if not prov:
        return None
    if not api_key:
        logger.warning(f"[QA] No API key configured for provider '{prov}' — skipping.")
        return None
    model = user_model or _qa_default_model(prov, task)
    if not model:
        logger.warning(
            f"[QA] Provider '{prov}' has no model configured and no '{task}' default in "
            "providers.json — set one on the chapter, series, or global settings."
        )
        return None
    return model


def _qa_cloud_llm(prov, api_key, user_model, prompt, routing_strategy, outcome=None):
    """Text QA against any provider in config/providers.json."""
    model = _resolve_qa_model(prov, api_key, user_model, "qaLLM")
    if not model:
        if outcome is not None:
            outcome["no_model"] = True
        return None
    try:
        return try_cloud_ai(
            prov,
            api_key,
            model,
            prompt,
            QA_JSON_SCHEMA,
            routing_strategy=routing_strategy,
            **({"outcome": outcome} if outcome is not None else {}),
        )
    except Exception as e:
        logger.error(f"[QA] LLM QA via '{prov}' with model '{model}' failed: {e}")
        return None


def _qa_cloud_vlm(prov, api_key, user_model, prompt, base64_image, routing_strategy, schema=None, outcome=None):
    """Vision QA against any provider in config/providers.json."""
    model = _resolve_qa_model(prov, api_key, user_model, "qaVLM")
    if not model:
        if outcome is not None:
            outcome["no_model"] = True
        return None
    try:
        return try_cloud_ai_vision(
            prov,
            api_key,
            model,
            prompt,
            base64_image,
            schema or QA_JSON_SCHEMA,
            routing_strategy=routing_strategy,
            **({"outcome": outcome} if outcome is not None else {}),
        )
    except Exception as e:
        logger.error(f"[QA] VLM QA via '{prov}' with model '{model}' failed: {e}")
        return None


def process_qa(job_data):
    image_id = job_data["imageId"]
    page_num = job_data.get("pageNumber")
    chapter_num = job_data.get("chapterNumber")
    queue_len = redis_client.llen("queue:qa")

    progress_str = ""
    if page_num is not None:
        progress_str = f" | Page {page_num}"
        if chapter_num is not None:
            progress_str += f" of Chapter {chapter_num}"
        progress_str += f" (Queue: {queue_len} remaining)"

    qa_mode_resolved = job_data.get("qaMode") or QA_MODE

    if qa_mode_resolved == "auto":
        provider = job_data.get("qaProvider") or getattr(QA_CONFIG, "provider", None)
        has_vlm = is_usable_model(job_data.get("qaVlmModel")) or is_usable_model(getattr(QA_CONFIG, "vlm_model", None))
        has_llm = is_usable_model(job_data.get("qaLlmModel")) or is_usable_model(getattr(QA_CONFIG, "llm_model", None))
        if has_vlm and provider:
            qa_mode_resolved = "vlm"
        elif has_llm and provider:
            qa_mode_resolved = "llm"
        else:
            qa_mode_resolved = "none"
        logger.info(
            f"[QA] AUTO mode resolved to '{qa_mode_resolved}' (provider={provider}, "
            f"vlm={'yes' if has_vlm else 'no'}, llm={'yes' if has_llm else 'no'})"
        )

    logger.info(f"[QA] Processing image: {image_id}{progress_str} (mode={qa_mode_resolved})")

    if job_data.get("qaAttempt", 0) > 0:
        logger.warning("[QA] Skipping QA because qaAttempt > 0 (One pass only to prevent loops)")
        _auto_pass_all(job_data)
        return

    if qa_mode_resolved == "none":
        _auto_pass_all(job_data)
    elif qa_mode_resolved == "llm":
        _process_qa_llm(job_data)
    elif qa_mode_resolved == "vlm":
        _process_qa_vlm(job_data)
    elif qa_mode_resolved == "hybrid":
        _process_qa_hybrid(job_data)
    else:
        logger.warning(f"[QA] Unknown QA_MODE={qa_mode_resolved}, falling back to auto-pass")
        _auto_pass_all(job_data)


def _hybrid_text_prompt(regions_metadata, only_ids=None):
    """The hybrid text review prompt. ``only_ids`` narrows the answer to the regions a later rung
    is asked about; the whole page's metadata stays in the prompt for conversation flow."""
    only_clause = ""
    if only_ids is not None:
        only_clause = (
            "\nThe other regions are context only. Return results ONLY for these regionIds: "
            f"{json.dumps(list(only_ids), ensure_ascii=False)}\n"
        )
    return f"""You are an expert bilingual Japanese-to-English manga translator and QA reviewer.
Your job is to evaluate translation quality and conversation flow based on text-only metadata.

For each region in the provided metadata, evaluate and check if:
1. The English translation is accurate, natural, and contextually appropriate compared to the original Japanese OCR text.
2. The conversation flow between dialogue regions feels coherent.
3. The original Japanese OCR transcription was bad/inaccurate:
   - If you can deduce the correct text, flag with ocrBad=true and provide correctedSourceText.
   - If the OCR text is garbage (like misread sound effects) and you CANNOT deduce it, flag needsReOcr=true.
   - If the region is completely unfixable or obscured, flag needsManualIntervention=true.
4. The reading order/bubble sequence is incorrect (flag with orderBad=true and provide suggestedReadingOrderIndex).

Status categories:
- "passed": No correction needed. Leave "qaFeedback" empty, or a few words at most.
- "direct_fix": If you have a better translation, output it directly. You must supply "directFix" object with correctedText. You MUST also provide detailed reasoning in "qaFeedback".
{REJECT_SFX_RULE}
- "failed": Translation error requiring a translation re-run. Specify "qaFeedback" with detailed correction notes/feedback to guide the re-translation. Your output must be strictly better. Do not send back the exact same text if flagging an error.

IMPORTANT: "qaFeedback" is only read for "failed" and "direct_fix" regions: there it must explain the problem in detail. For "passed" regions keep it empty or a few words.

IMPORTANT: Every result MUST include both a "directFix" object and an "escalation" object. They are
never omitted. When a field does not apply, send its empty value rather than leaving it out —
empty string for text fields, false for flags, 0 for numbers.
  - "directFix" always carries: correctedText, suggestedFontSize
  - "escalation" always carries: ocrBad, correctedSourceText, needsReOcr, needsManualIntervention,
    orderBad, suggestedReadingOrderIndex, fitOnly
The ocrBad / needsReOcr / needsManualIntervention / orderBad flags described above live inside
"escalation". Describing a problem only in "qaFeedback" prose has no effect — the flags are what
route the fix. In particular, if the OCR text is unreadable, set escalation.needsReOcr to true;
asking for a re-OCR in prose alone will instead re-run the translation over the same bad text.

Region Metadata:
{json.dumps(regions_metadata, ensure_ascii=False, indent=2)}
{only_clause}
You MUST return a JSON object containing a "results" key with an array of objects conforming to the requested schema. No other text."""


def _process_qa_hybrid(job_data):
    image_id = job_data.get("imageId")
    page_id = job_data.get("pageId")
    logger.info(f"[QA] Processing Hybrid QA check for page: {page_id or image_id}")

    try:
        backend_url = CALLBACK_URL.replace("/jobs/callback", f"/images/{image_id}")
        chapter_id = job_data.get("chapterId")
        page_id = job_data.get("pageId")
        if page_id:
            backend_url += f"?pageId={page_id}"
            if chapter_id:
                backend_url += f"&chapterId={chapter_id}"
        elif chapter_id:
            backend_url += f"?chapterId={chapter_id}"
        res = requests.get(backend_url, headers=backend_headers())
        if res.status_code != 200:
            logger.error(f"[QA] Failed to get page/image info: {res.status_code}")
            return
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
        if not ocr_regions:
            logger.warning("[QA] No OCR regions found. Skipping Hybrid QA.")
            _auto_pass_all(job_data)
            return
    except Exception as e:
        logger.error(f"[QA] Error fetching image details: {e}")
        raise

    qa_regions = _translation_qa_regions(ocr_regions)
    # Build metadata only for replacement-authorized translation QA targets.
    regions_metadata = []
    for r in qa_regions:
        regions_metadata.append(
            {
                "regionId": r["id"],
                "ocrText": r["text"],
                "regionType": _region_type(r),
                "ocrScore": r.get("ocrScore") or r.get("confidence") or 1.0,
                "translatedText": r.get("translatedText") or "",
                "translationScore": r.get("translationScore") or 1.0,
                "readingOrder": r.get("bubbleReadingOrder") or 0,
            }
        )

    logger.debug(f"[QA] LLM QA input metadata (regions_metadata) for Hybrid pass:\n{log_payload(regions_metadata)}")

    provider = (job_data.get("qaProvider") or QA_CONFIG.provider) if regions_metadata else ""
    api_key = QA_CONFIG.resolve_key(provider) if provider else None
    routing_strategy = job_data.get("routingStrategy") or "lowest-cost"
    text_regions_by_id = {str(r["id"]): r for r in qa_regions}
    target_ids = [str(r["id"]) for r in qa_regions]

    def ask_text(model, missing, _uncertain, outcome):
        """One text rung, asked only about the regions no earlier rung judged (refusal plan §6)."""
        prompt = _hybrid_text_prompt(regions_metadata, None if len(missing) == len(target_ids) else missing)
        if model is LOCAL:
            try:
                reply = try_local_ai(prompt, json.dumps(regions_metadata), QA_JSON_SCHEMA)
            except Exception as e:
                logger.error(f"[QA] LLM QA via Local LLM failed: {e}")
                reply = None
        else:
            user_model = model or job_data.get("qaLlmModel") or QA_CONFIG.llm_model
            # AUDIT-Q3: dropped a `cache_key` that was built, logged with a hardcoded (hit=False)
            # and then thrown away. There is no QA cache, so the line reported a 0% hit rate.
            with answer_budget(qa_answer_tokens(len(missing))):
                reply = _qa_cloud_llm(provider, api_key, user_model, prompt, routing_strategy, outcome=outcome)
        reply = _usable_reply(provider, model, reply, stage="qa_llm", outcome=outcome)
        parsed = _parse_qa_response(reply)
        if parsed is None:
            if reply:
                outcome["unparseable"] = True
            return {}, {}
        targets = [text_regions_by_id[rid] for rid in missing]
        answers = _unique_by_region([r for r in parsed[0] if isinstance(r, dict)])
        return {v["regionId"]: v for v in _sanitize_qa_results(answers, targets, label="LLM")}, {}

    # The configured model, then the deployment's same-provider fallbacks, then a permitted local
    # text model. A later rung keeps every valid verdict an earlier one gave and is asked only about
    # the rest; it never stands in for the vision review below.
    text_chain: list[str | None] = list(_qa_llm_model_chain(job_data, provider)) if provider else []
    if regions_metadata and _local_model_permitted(provider, "LOCAL_LLM_MODEL"):
        text_chain.append(LOCAL)
    text_judged, _, text_record = fill_coverage("text", text_chain, ask_text, target_ids)
    results = [text_judged[rid] for rid in target_ids if rid in text_judged]
    if not text_record.complete:
        # OQ-02: a text pass that did not cover the page is not trusted as a whole, so none of its
        # fixes are applied. The VLM pass still judges the page as it stands.
        logger.warning(
            f"[QA] Hybrid text pass incomplete ({text_record.missing} region(s) without a verdict); "
            "applying none of its fixes before the VLM pass."
        )
        results = []

    # Call backend prepare endpoint to apply fixes and set visibility
    prepare_url = CALLBACK_URL.replace("/jobs/callback", f"/images/{image_id}/qa-hybrid-prepare")
    try:
        prep_res = requests.post(
            prepare_url,
            json={
                "pageId": job_data.get("pageId"),
                "qaResults": results,
            },
            headers=backend_headers(),
        )
        logger.info(f"[QA] Hybrid QA preparation status code: {prep_res.status_code}")
    except Exception as e:
        logger.error(f"[QA] Failed to post Hybrid QA preparation: {e}")
        raise

    # The prepare endpoint applied the first pass's fixes, snapshotted the page and returned the
    # immutable render payload; draw it through the browser renderer so the VLM judges the same
    # pixels the export will carry (tracker R1). 204 means the image has no page — nothing to render.
    if prep_res.status_code == 204:
        logger.warning("[QA] Hybrid QA: image has no page; skipping the VLM pass.")
        return
    prep_res.raise_for_status()
    from worker.page_scene_renderer import render_page_scene

    # The prepared scene is rendered under this QA job's own attempt identity, so its artifact key
    # cannot collide with a render job's, or with another QA attempt's.
    render_result = render_page_scene(
        {**prep_res.json(), "jobId": job_data.get("jobId"), "attempt": job_data.get("attempt", 1)}
    )

    # Now run VLM check on updated render
    try:
        res = requests.get(backend_url, headers=backend_headers())
        if res.status_code != 200:
            logger.error(f"[QA] Failed to get updated image info: {res.status_code}")
            return
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
        if not ocr_regions:
            logger.warning("[QA] No OCR regions found. Skipping VLM QA.")
            _auto_pass_all(job_data)
            return
    except Exception as e:
        logger.error(f"[QA] Error fetching image details: {e}")
        raise
    qa_regions = _translation_qa_regions(ocr_regions)

    # Download original image
    try:
        original_bytes = download_image(image_info)
    except Exception as e:
        logger.error(f"[QA] Error downloading original image: {e}")
        raise

    # Judge the exact immutable PNG rendered from the prepared scene, never a page-global key.
    rendered_bytes = _read_render_artifact(render_result["artifact"])

    try:
        img1 = Image.open(io.BytesIO(original_bytes)).convert("RGB")
        img2 = Image.open(io.BytesIO(rendered_bytes)).convert("RGB")

        w1, h1 = img1.size
        w2, h2 = img2.size
        combined_width = w1 + w2
        combined_height = max(h1, h2)

        combined_img = Image.new("RGB", (combined_width, combined_height), (255, 255, 255))
        combined_img.paste(img1, (0, 0))
        combined_img.paste(img2, (w1, 0))

        combined_buf = io.BytesIO()
        combined_img.save(combined_buf, format="JPEG", quality=85)
        combined_base64 = base64.b64encode(combined_buf.getvalue()).decode("utf-8")

        import time

        from worker.config import ENABLE_QA_AUDIT_CACHE, QA_AUDIT_CACHE_DIR

        if ENABLE_QA_AUDIT_CACHE:
            try:
                os.makedirs(QA_AUDIT_CACHE_DIR, exist_ok=True)
                audit_path = os.path.join(QA_AUDIT_CACHE_DIR, f"{image_id}_{int(time.time())}.jpg")
                combined_img.save(audit_path, format="JPEG", quality=85)
            except Exception as e:
                logger.error(f"[QA] Failed to write QA audit cache image: {e}")
    except Exception as e:
        logger.error(f"[QA] Error combining images: {e}")
        raise

    # The VLM sees every successful translation-layer element -- the complete page by default,
    # or one crop pair per region when QA_VLM_TILED is on. It decides
    # which candidate SFX/gibberish must be hidden after visual inspection, and -- as in VLM mode --
    # what each uncertain region (`cleanup_review`: cleanup found no glyphs) really is. Without
    # those verdicts the backend keeps such a region's text hidden for good.
    uncertain_regions = [r for r in ocr_regions if r.get("qaStatus") == "cleanup_review"]
    uuid_by_label = _region_labels(ocr_regions)
    label_by_uuid = {uuid: label for label, uuid in uuid_by_label.items()}

    # Optionally judge a sheet of per-region crop pairs rather than the two whole pages.
    combined_base64, tiled_sheet_sent, skipped = _maybe_tile(
        img1,
        img2,
        qa_regions,
        uncertain_regions,
        label_by_uuid,
        combined_base64,
        crops=bool(job_data.get("qaVisionCrops")),
        skip_uncroppable=bool(job_data.get("qaSkipUncroppable")),
        layer_elements=image_info.get("layerElements"),
    )
    qa_regions, uncertain_regions = _without_skipped(qa_regions, uncertain_regions, skipped)
    # Vision review: its own chain (the series model, "Vision QA models to try next", the global
    # default), then a permitted local vision model. Every eligible displayed translation is judged,
    # not just the text pass's failures, and a text verdict never stands in for a vision one.
    ask_vision = _vision_asker(
        provider=provider,
        api_key=QA_CONFIG.resolve_key(provider),
        routing_strategy=routing_strategy,
        image_base64=combined_base64,
        tiled=tiled_sheet_sent,
        qa_regions=qa_regions,
        uncertain_regions=uncertain_regions,
        uuid_by_label=uuid_by_label,
    )
    vision_chain: list[str | None] = list(_qa_vlm_model_chain(job_data, provider)) if provider else []
    if _local_model_permitted(provider, "LOCAL_VLM_MODEL"):
        vision_chain.append(LOCAL)
    if combined_base64 is None:
        # Every region skipped leaves nothing to send: no model is asked about an empty request.
        vision_chain = []
    judged, checked, vision_record = fill_coverage(
        "vision",
        vision_chain,
        ask_vision,
        [str(r["id"]) for r in qa_regions],
        [str(r["id"]) for r in uncertain_regions],
    )
    results_vlm = [judged[str(r["id"])] for r in qa_regions if str(r["id"]) in judged]
    uncertain_checks = [checked[str(r["id"])] for r in uncertain_regions if str(r["id"]) in checked]

    accounting = _qa_accounting(
        job_data,
        results_vlm,
        qa_regions,
        render_result=render_result,
        skipped=skipped,
        stages=[text_record.as_dict(), vision_record.as_dict()],
    )

    if not results_vlm:
        # Deliberately not auto-passing. Fabricating a pass for every region is what made a failed
        # QA call indistinguishable from a clean page; an empty list tells the backend QA did not
        # run, and it records that instead of a verdict.
        logger.warning("[QA] No usable VLM results — reporting no verdict rather than auto-passing.")

    # Call backend
    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": image_id,
        "pageId": job_data.get("pageId"),
        "qaResults": results_vlm,
        "uncertainChecks": uncertain_checks,
        **accounting,
    }
    from worker.utils.rate_limit import build_cost_payload, format_cost, get_job_costs

    cost_payload = build_cost_payload(get_job_costs())
    if cost_payload:
        callback_payload["cost"] = cost_payload
        # Counted per model so a refusal shows up as a refusal rather than as a flaky
        # provider, and so the manual redo variants have something to measure against.
        refusals = refusal_counts()
        if refusals:
            callback_payload["refusalCounts"] = refusals
        total_estimated_cost = cost_payload.get("estimated_cost")
        total_prompt_tokens = cost_payload["prompt_tokens"]
        total_completion_tokens = cost_payload["completion_tokens"]

        cost_str = format_cost(total_estimated_cost)
        if cost_payload["unknown_calls"]:
            cost_str += f" ({cost_payload['unknown_calls']} of {len(cost_payload['breakdown'])} calls unpriced)"

        logger.info(
            f"[QA] Hybrid QA VLM pass estimated cost: {cost_str} "
            f"(Tokens: in={total_prompt_tokens}, out={total_completion_tokens})"
        )
    try:
        res = requests.post(f"{CALLBACK_URL}/qa", json=callback_payload, headers=backend_headers(), timeout=(5, 30))
        res.raise_for_status()
        mark_settled_by_callback()
        logger.debug(f"[QA] Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"[QA] Failed to post QA callback to backend: {e}")
        raise


def _auto_pass_all(job_data):
    image_id = job_data["imageId"]
    logger.warning(f"[QA] Skipping QA (QA_MODE=none) for image: {image_id}")

    try:
        backend_url = CALLBACK_URL.replace("/jobs/callback", f"/images/{image_id}")
        chapter_id = job_data.get("chapterId")
        page_id = job_data.get("pageId")
        if page_id:
            backend_url += f"?pageId={page_id}"
            if chapter_id:
                backend_url += f"&chapterId={chapter_id}"
        elif chapter_id:
            backend_url += f"?chapterId={chapter_id}"
        res = requests.get(backend_url, headers=backend_headers())
        if res.status_code != 200:
            logger.error(f"[QA] Failed to get image info: {res.status_code}")
            return
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
    except Exception as e:
        logger.error(f"[QA] Error fetching image details: {e}")
        raise

    # Settled (rejected) and unjudged-uncertain regions keep their state: a bypass is not a verdict
    # that the ornament OCR misread is now fine, or that a hidden uncertain region was checked.
    ocr_regions = [r for r in ocr_regions if r.get("qaStatus") not in {"cleanup_review", *SETTLED_NOT_DIALOGUE}]
    results = []
    for r in ocr_regions:
        results.append(
            {
                "regionId": r["id"],
                "qaStatus": "passed",
                "qaScore": 1.0,
                "qaFeedback": "Auto-passed (QA bypassed)",
            }
        )

    # QA is bypassed, not judged: the targets are every region, and each gets a stated pass.
    accounting = _qa_accounting(
        job_data,
        results,
        [{"id": r["id"]} for r in ocr_regions],
        judged=bool(job_data.get("renderArtifact")),
    )

    # Call backend
    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": image_id,
        "pageId": job_data.get("pageId"),
        "qaResults": results,
        **accounting,
    }
    from worker.utils.rate_limit import build_cost_payload, format_cost, get_job_costs

    cost_payload = build_cost_payload(get_job_costs())
    if cost_payload:
        callback_payload["cost"] = cost_payload
        # Counted per model so a refusal shows up as a refusal rather than as a flaky
        # provider, and so the manual redo variants have something to measure against.
        refusals = refusal_counts()
        if refusals:
            callback_payload["refusalCounts"] = refusals
        total_estimated_cost = cost_payload.get("estimated_cost")
        total_prompt_tokens = cost_payload["prompt_tokens"]
        total_completion_tokens = cost_payload["completion_tokens"]

        cost_str = format_cost(total_estimated_cost)
        if cost_payload["unknown_calls"]:
            cost_str += f" ({cost_payload['unknown_calls']} of {len(cost_payload['breakdown'])} calls unpriced)"

        logger.info(
            f"[QA] Auto-pass QA job estimated cost: {cost_str} "
            f"(Tokens: in={total_prompt_tokens}, out={total_completion_tokens})"
        )
    try:
        res = requests.post(f"{CALLBACK_URL}/qa", json=callback_payload, headers=backend_headers(), timeout=(5, 30))
        res.raise_for_status()
        mark_settled_by_callback()
        logger.debug(f"[QA] Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"[QA] Failed to post QA callback to backend: {e}")
        raise


def _process_qa_llm(job_data):
    image_id = job_data["imageId"]
    logger.info(f"[QA] Processing text-only LLM QA check for image: {image_id}")

    try:
        backend_url = CALLBACK_URL.replace("/jobs/callback", f"/images/{image_id}")
        chapter_id = job_data.get("chapterId")
        page_id = job_data.get("pageId")
        if page_id:
            backend_url += f"?pageId={page_id}"
            if chapter_id:
                backend_url += f"&chapterId={chapter_id}"
        elif chapter_id:
            backend_url += f"?chapterId={chapter_id}"
        res = requests.get(backend_url, headers=backend_headers())
        if res.status_code != 200:
            logger.error(f"[QA] Failed to get image info: {res.status_code}")
            return
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
        if not ocr_regions:
            logger.warning("[QA] No OCR regions found. Skipping LLM QA.")
            _auto_pass_all(job_data)
            return
    except Exception as e:
        logger.error(f"[QA] Error fetching image details: {e}")
        raise

    # Per-region QA follows actual translation-layer elements, not canonical-scene cleanup
    # authorization. It can therefore reject/hide SFX after inspecting the translation.
    qa_regions = _translation_qa_regions(ocr_regions)
    regions_metadata = []
    for r in qa_regions:
        regions_metadata.append(
            {
                "regionId": r["id"],
                "ocrText": r["text"],
                "regionType": _region_type(r),
                "ocrScore": r.get("ocrScore") or r.get("confidence") or 1.0,
                "translatedText": r.get("translatedText") or "",
                "translationScore": r.get("translationScore") or 1.0,
                "readingOrder": r.get("bubbleReadingOrder") or 0,
            }
        )

    logger.debug(f"[QA] LLM QA input metadata (regions_metadata):\n{log_payload(regions_metadata)}")

    prompt = f"""You are an expert bilingual Japanese-to-English manga translator and QA reviewer.
Your job is to evaluate translation quality and conversation flow based on text-only metadata.

For each region in the provided metadata, evaluate and check if:
1. The English translation is accurate, natural, and contextually appropriate compared to the original Japanese OCR text.
2. The conversation flow between dialogue regions feels coherent.
3. The original Japanese OCR transcription was bad/inaccurate:
   - If you can deduce the correct text, flag with ocrBad=true and provide correctedSourceText.
   - If the OCR text is garbage (like misread sound effects) and you CANNOT deduce it, flag needsReOcr=true.
   - If the region is completely unfixable or obscured, flag needsManualIntervention=true.
4. The reading order/bubble sequence is incorrect (flag with orderBad=true and provide suggestedReadingOrderIndex).

Status categories:
- "passed": No correction needed. Leave "qaFeedback" empty, or a few words at most.
- "direct_fix": If you have a better translation, output it directly. You must supply "directFix" object with correctedText. You MUST also provide detailed reasoning in "qaFeedback".
{REJECT_SFX_RULE}
- "failed": Translation error requiring a translation re-run. Specify "qaFeedback" with detailed correction notes/feedback to guide the re-translation. Your output must be strictly better. Do not send back the exact same text if flagging an error.

IMPORTANT: "qaFeedback" is only read for "failed" and "direct_fix" regions: there it must explain the problem in detail. For "passed" regions keep it empty or a few words.

IMPORTANT: Every result MUST include both a "directFix" object and an "escalation" object. They are
never omitted. When a field does not apply, send its empty value rather than leaving it out —
empty string for text fields, false for flags, 0 for numbers.
  - "directFix" always carries: correctedText, suggestedFontSize
  - "escalation" always carries: ocrBad, correctedSourceText, needsReOcr, needsManualIntervention,
    orderBad, suggestedReadingOrderIndex, fitOnly
The ocrBad / needsReOcr / needsManualIntervention / orderBad flags described above live inside
"escalation". Describing a problem only in "qaFeedback" prose has no effect — the flags are what
route the fix. In particular, if the OCR text is unreadable, set escalation.needsReOcr to true;
asking for a re-OCR in prose alone will instead re-run the translation over the same bad text.

Region Metadata:
{json.dumps(regions_metadata, ensure_ascii=False, indent=2)}

You MUST return a JSON object containing a "results" key with an array of objects conforming to the requested schema. No other text."""

    provider = (job_data.get("qaProvider") or QA_CONFIG.provider) if regions_metadata else ""
    api_key = QA_CONFIG.resolve_key(provider) if provider else None
    routing_strategy = job_data.get("routingStrategy") or "lowest-cost"

    qa_response = None

    def attempt_llm(prov, model_override=None):
        user_model = model_override or job_data.get("qaLlmModel") or QA_CONFIG.llm_model
        with answer_budget(qa_answer_tokens(len(regions_metadata))):
            return _qa_cloud_llm(prov, api_key, user_model, prompt, routing_strategy)

    local_only = provider in ("ollama", "lmstudio")
    if local_only:
        local_llm_model = os.environ.get("LOCAL_LLM_MODEL", "").strip()
        if local_llm_model:
            try:
                qa_response = try_local_ai(prompt, json.dumps(regions_metadata), QA_JSON_SCHEMA)
            except Exception as e:
                logger.error(f"[QA] LLM QA via Local LLM failed: {e}")
    else:
        # Try the preferred provider first
        if provider:
            user_model = job_data.get("qaLlmModel") or QA_CONFIG.llm_model
            qa_response = attempt_llm(provider, user_model)

            if not qa_response:
                use_fallback_models = job_data.get("useFallbackModels", True)
                if use_fallback_models:
                    global_model = QA_CONFIG.llm_model
                    global_provider = QA_CONFIG.provider
                    if global_provider == provider and global_model and global_model != user_model:
                        logger.warning(f"[QA] Falling back to global default LLM model '{global_model}'...")
                        qa_response = attempt_llm(provider, global_model)
                    else:
                        logger.warning("[QA] No fallback applied (global provider different or model identical).")

    results = []
    if logger.isEnabledFor(logging.DEBUG) and qa_response:
        logger.debug(f"[QA] Raw LLM Response: {qa_response}")

    if qa_response:
        try:
            cleaned = qa_response.strip()
            if cleaned.startswith("```"):
                lines = cleaned.splitlines()
                if lines[0].startswith("```"):
                    lines = lines[1:]
                if lines and lines[-1].startswith("```"):
                    lines = lines[:-1]
                cleaned = "\n".join(lines).strip()
            parsed = json.loads(cleaned)
            results = parsed.get("results") or []
        except Exception as e:
            logger.error(f"[QA] Failed to parse LLM response: {e}. Raw response: {log_payload(qa_response)}")

    accounting = _qa_accounting(job_data, results, qa_regions)
    results = _sanitize_qa_results(results, qa_regions, label="LLM")

    if not results:
        # Deliberately not auto-passing. Fabricating a pass for every region is what made a failed
        # QA call indistinguishable from a clean page; an empty list tells the backend QA did not
        # run, and it records that instead of a verdict.
        logger.warning("[QA] No usable LLM results — reporting no verdict rather than auto-passing.")

    logger.debug(f"[QA] LLM QA results output:\n{log_payload(results)}")

    # Call backend
    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": image_id,
        "pageId": job_data.get("pageId"),
        "qaResults": results,
        **accounting,
    }
    from worker.utils.rate_limit import build_cost_payload, format_cost, get_job_costs

    cost_payload = build_cost_payload(get_job_costs())
    if cost_payload:
        callback_payload["cost"] = cost_payload
        # Counted per model so a refusal shows up as a refusal rather than as a flaky
        # provider, and so the manual redo variants have something to measure against.
        refusals = refusal_counts()
        if refusals:
            callback_payload["refusalCounts"] = refusals
        total_estimated_cost = cost_payload.get("estimated_cost")
        total_prompt_tokens = cost_payload["prompt_tokens"]
        total_completion_tokens = cost_payload["completion_tokens"]

        cost_str = format_cost(total_estimated_cost)
        if cost_payload["unknown_calls"]:
            cost_str += f" ({cost_payload['unknown_calls']} of {len(cost_payload['breakdown'])} calls unpriced)"

        logger.info(
            f"[QA] LLM QA job estimated cost: {cost_str} "
            f"(Tokens: in={total_prompt_tokens}, out={total_completion_tokens})"
        )
    try:
        res = requests.post(f"{CALLBACK_URL}/qa", json=callback_payload, headers=backend_headers(), timeout=(5, 30))
        res.raise_for_status()
        mark_settled_by_callback()
        logger.debug(f"[QA] Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"[QA] Failed to post QA callback to backend: {e}")
        raise


def _page_shown(original, regions, margin):
    """The share of the original page the crops cover, counted once per pixel.

    Overlapping boxes must not inflate this, so it rasterises the union into a mask rather than
    summing areas. Near 100% means the sheet is the page with its gutters cut out, and carries
    very nearly as much of the artwork as the composite does.
    """
    mask = Image.new("L", original.size, 0)
    draw = ImageDraw.Draw(mask)
    for region in regions:
        try:
            x = int(region["bboxX"])
            y = int(region["bboxY"])
            w = int(region["bboxW"])
            h = int(region["bboxH"])
        except (KeyError, TypeError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        draw.rectangle(
            [
                max(0, x - margin),
                max(0, y - margin),
                min(original.width, x + w + margin),
                min(original.height, y + h + margin),
            ],
            fill=255,
        )
    total = original.width * original.height
    return (mask.histogram()[255] / total) if total else 0.0


def _without_skipped(qa_regions, uncertain_regions, skipped):
    """Both region lists without the regions left out of vision QA.

    Everything downstream -- the prompt, each model rung, the integrity report, the verdict list
    and ``qaTargetIds`` -- has to use these filtered lists. One that kept the full list would report
    the skipped regions as missing verdicts, and the backend would reject the whole page.
    """
    if not skipped:
        return qa_regions, uncertain_regions
    gone = {entry["regionId"] for entry in skipped}
    return (
        [region for region in qa_regions if str(region.get("id")) not in gone],
        [region for region in uncertain_regions if str(region.get("id")) not in gone],
    )


def _asked_about(qa_regions, uncertain_regions):
    """Every region the vision prompt will ask about, in order, deduplicated by id.

    The two lists are disjoint by construction -- ``_translation_qa_regions`` drops
    ``cleanup_review`` and the uncertain list is exactly those -- so a sheet built from the
    translation targets alone shows none of the uncertain boxes. The prompt would still ask the
    model to classify each of them from artwork it was never sent, and an uncertain verdict
    decides whether that region's text stays hidden for good. Deduplicated anyway, so this does
    not depend on them staying disjoint.
    """
    seen = set()
    merged = []
    for region in list(qa_regions) + list(uncertain_regions):
        key = str(region.get("id"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(region)
    return merged


def _maybe_tile(
    original,
    rendered,
    qa_regions,
    uncertain_regions,
    label_by_uuid,
    page_base64,
    *,
    crops=False,
    skip_uncroppable=False,
    layer_elements=None,
):
    """Swap the page composite for a tile sheet when the job's `qaVisionCrops` setting is on.

    ``layer_elements`` are the page's elements as the backend's image details list them. Each
    crop takes in the box its region's English is drawn in (see ``_crop_box``), so the model sees
    all of what it is asked to judge.

    Returns ``(base64, tiled, skipped)``. Both vision paths call this instead of building the sheet
    themselves: the two had the same twenty lines, and the one thing the sheet must get right --
    that a row's label is the number the verdicts will come back under -- is a map that reads
    the same in either direction and silently labels every row ``?`` when passed the wrong one.

    The sheet must carry a row for *every* region the prompt asks about. A region the prompt
    names but the sheet omits is one the model answers about blind, and both kinds of answer are
    writes: a translation verdict rewrites or escalates the text, an uncertain verdict decides
    whether it stays hidden. So when a region cannot be cropped (see ``_crop_box``) there are two
    honest choices, and the job's `qaSkipUncroppable` setting picks one:

    * off (the default): send the whole page instead, as before;
    * on: leave that region out of the request altogether. ``skipped`` lists each such region as
      ``{"regionId", "reason"}``; the caller drops them from its targets and reports them, and the
      backend flags each for a person instead of treating it as a gap. When nothing can be
      cropped, ``base64`` is None: there is nothing to send.
    """
    if not crops:
        return page_base64, False, []
    regions = _asked_about(qa_regions, uncertain_regions)
    drawn = _drawn_extents(layer_elements)
    dropped = _uncroppable(original, regions, label_by_uuid, QA_VLM_TILE_MARGIN, drawn)
    if dropped and not skip_uncroppable:
        logger.warning(
            f"[QA] Vision crops are on but {len(dropped)} of {len(regions)} region(s) cannot be "
            f"cropped ({'; '.join(reason for _, reason in dropped[:3])}); sending the page."
        )
        return page_base64, False, []
    skipped = [{"regionId": region_id, "reason": reason} for region_id, reason in dropped]
    skipped_ids = {region_id for region_id, _ in dropped}
    keep = [region for region in regions if str(region.get("id")) not in skipped_ids]
    if skipped:
        logger.warning(
            f"[QA] Leaving {len(skipped)} region(s) out of vision QA, flagged for review: "
            f"{'; '.join(reason for _, reason in dropped[:3])}"
        )
    if not keep:
        return None, False, skipped
    sheet, tiled_labels = _tile_sheet(original, rendered, keep, label_by_uuid, QA_VLM_TILE_MARGIN, drawn)
    if sheet is None or len(tiled_labels) != len(keep):
        # _uncroppable and _tile_sheet share _crop_box, so this cannot happen; if it ever does,
        # the page is the safe answer, not a sheet that misses a region it asks about.
        logger.warning("[QA] The crop sheet does not match the regions asked about; sending the page.")
        return page_base64, False, []
    # Logged, not enforced. The sheet's point is to put less of the page in frame, and how much
    # less is what the comparison has to measure -- a threshold picked here would be a guess
    # wearing the clothes of a measurement. `page_shown` is the share of the original page the
    # crops cover, counted once per pixel so overlapping boxes do not inflate it; near 100% means
    # the sheet is the page with the gutters cut out and is unlikely to be declined any less often.
    logger.info(
        f"[QA] Vision QA on a tile sheet: {len(tiled_labels)} region(s), "
        f"{sheet.width}x{sheet.height} ({sheet.width * sheet.height / 1e6:.2f} MP) instead of the "
        f"{original.width + rendered.width}x{max(original.height, rendered.height)} "
        f"({(original.width + rendered.width) * max(original.height, rendered.height) / 1e6:.2f} MP) "
        f"page composite; page_shown={_page_shown(original, keep, QA_VLM_TILE_MARGIN):.0%}"
    )
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8"), True, skipped


def _number(value):
    """``value`` as a float, or None when it is missing, a bool or not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _drawn_extents(layer_elements):
    """``{region id: (x0, y0, x1, y1)}``: where each region's English is drawn on the page.

    The union of the region's shown, non-empty translation elements (a region-redo overlay sits on
    the layer under it), as page pixels. A turned element counts by the upright box around it,
    turned about its centre as the renderer turns it.
    """
    extents = {}
    for element in layer_elements or []:
        if not isinstance(element, dict):
            continue
        region_id = element.get("regionId")
        if not region_id or str(element.get("layerType") or "").lower() != "translation":
            continue
        if element.get("layerVisible") is False or element.get("visible") is False:
            continue
        if not str(element.get("text") or "").strip():
            continue
        x, y = _number(element.get("x")), _number(element.get("y"))
        w, h = _number(element.get("maxWidth")), _number(element.get("maxHeight"))
        if x is None or y is None or w is None or h is None or w <= 0 or h <= 0:
            continue
        box = (x, y, x + w, y + h)
        degrees = _number(element.get("rotation")) or 0.0
        if degrees % 360:
            radians = math.radians(degrees)
            cos, sin = abs(math.cos(radians)), abs(math.sin(radians))
            half_w, half_h = (w * cos + h * sin) / 2, (w * sin + h * cos) / 2
            cx, cy = x + w / 2, y + h / 2
            box = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
        known = extents.get(str(region_id))
        if known:
            box = (min(known[0], box[0]), min(known[1], box[1]), max(known[2], box[2]), max(known[3], box[3]))
        extents[str(region_id)] = box
    return extents


def _bubble_extent(region, x, y, w, h):
    """The region's detected balloon as ``(x0, y0, x1, y1)`` when it holds the text box, else None."""
    bx, by = _number(region.get("bubbleX")), _number(region.get("bubbleY"))
    bw, bh = _number(region.get("bubbleW")), _number(region.get("bubbleH"))
    if bx is None or by is None or bw is None or bh is None or bw <= 0 or bh <= 0:
        return None
    # A balloon that does not even touch the text is another region's: leave it out.
    if bx > x + w or by > y + h or bx + bw < x or by + bh < y:
        return None
    return (bx, by, bx + bw, by + bh)


def _crop_box(region, original, label_by_uuid, margin, drawn=None):
    """``(box, label)`` for a region the sheet can show, or ``(None, reason)`` for one it cannot.

    The box takes in the source text, the balloon it sits in and the box its English is drawn in
    (``drawn``, from ``_drawn_extents``), plus ``margin``. Cropped to the source text alone, it cut
    the sides off English laid out across a wider balloon than the Japanese column: the model then
    reported text running out of the bubble on all 43 regions it flagged for fit on one chapter,
    and none of them did (2026-12-15). A short fragment cropped alone also looked like a sound
    effect; with its balloon in frame, it reads as part of the line.

    The four ways a region cannot be cropped, in plain words for the review note: its box is
    missing or not a number; its box has no area; its box lies entirely outside the page
    (coordinates from a differently sized image, say); or it has no number to answer under.
    """
    try:
        x = int(region["bboxX"])
        y = int(region["bboxY"])
        w = int(region["bboxW"])
        h = int(region["bboxH"])
    except (KeyError, TypeError, ValueError):
        return None, "its box is missing or not a number"
    if w <= 0 or h <= 0:
        return None, "its box has no area"
    x0, y0, x1, y1 = float(x), float(y), float(x + w), float(y + h)
    for extra in (_bubble_extent(region, x, y, w, h), (drawn or {}).get(str(region.get("id")))):
        if extra:
            x0, y0, x1, y1 = min(x0, extra[0]), min(y0, extra[1]), max(x1, extra[2]), max(y1, extra[3])
    box = (
        max(0, math.floor(x0) - margin),
        max(0, math.floor(y0) - margin),
        min(original.width, math.ceil(x1) + margin),
        min(original.height, math.ceil(y1) + margin),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return None, "its box lies outside the page"
    label = label_by_uuid.get(str(region.get("id")))
    if label is None:
        return None, "it has no region number to answer under"
    return (box, str(label)), None


def _uncroppable(original, regions, label_by_uuid, margin, drawn=None):
    """``[(region_id, reason)]`` for every region the crop sheet cannot show."""
    dropped = []
    for region in regions:
        cropped, reason = _crop_box(region, original, label_by_uuid, margin, drawn)
        if cropped is None:
            dropped.append((str(region.get("id")), reason))
    return dropped


def _tile_sheet(original, rendered, regions, label_by_uuid, margin, drawn=None):
    """One image of per-region crop pairs, instead of two whole pages side by side.

    Each row is a region: its box from the original page beside the same box from the render, with
    ``margin`` pixels of surrounding artwork so a collision with neighbouring linework is still
    visible. Rows are labelled with the number the Reader shows, which is what the prompt and the
    verdicts use, so the model never has to be told where a region is -- it is looking at it.

    ``label_by_uuid`` maps region uuid to that number. A region it cannot label is dropped: an
    unlabelled row is one whose verdict could not be matched back to a region, which is worse
    than not sending it. Hand this the reverse map and every row drops, so the caller falls back
    to the page and says so, instead of asking for verdicts on anonymous crops.

    Rows pack into columns, each column bounded by the original page's height. A single column
    was measured at 670x6385 for a 30-region page -- as many pixels as the composite it replaces,
    and with a long edge four times the page's own. Providers cap the long edge (around 1568 px),
    so that strip came back downscaled to the point where an 11 px label was under 3 px tall and
    the model could not read the numbers its verdicts had to cite. Columns keep the long edge near
    the page's, which is the size the composite already ships at today.

    Returns ``(image, labels_in_order)`` or ``(None, [])`` when no region has a usable, labelled
    box.
    """
    gap = 8
    # Label gutter and glyph size scale together, so the numbers survive a provider's downscale.
    label_px = 28
    label_width = 52
    divider_shade = (160, 160, 160)

    cells = []
    for region in regions:
        cropped, _reason = _crop_box(region, original, label_by_uuid, margin, drawn)
        if cropped is None:
            continue
        box, label = cropped
        left = original.crop(box)
        # The render is the same page at the same size, so the same box is the same region. When a
        # renderer has produced a different canvas, fall back to a blank of the right shape rather
        # than cropping somewhere arbitrary and inviting a verdict about the wrong bubble.
        right = rendered.crop(box) if rendered.size == original.size else Image.new("RGB", left.size, (255, 255, 255))
        cells.append((str(label), left, right))

    if not cells:
        return None, []

    # Pack top-to-bottom into columns no taller than the page, so the sheet's long edge stays in
    # the range the composite already uses. One cell taller than the page still gets its own
    # column rather than being dropped.
    column_limit = max(original.height, max(max(c[1].height, c[2].height) + gap for c in cells))
    columns = [[]]
    used = gap
    for cell in cells:
        row_height = max(cell[1].height, cell[2].height) + gap
        if columns[-1] and used + row_height > column_limit:
            columns.append([])
            used = gap
        columns[-1].append(cell)
        used += row_height

    column_widths = [label_width + max(c[1].width + gap + c[2].width for c in col) + gap for col in columns]
    column_heights = [sum(max(c[1].height, c[2].height) + gap for c in col) + gap for col in columns]
    sheet = Image.new("RGB", (sum(column_widths), max(column_heights)), (235, 235, 235))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=label_px)
    except TypeError:  # pragma: no cover - Pillow older than 10.1
        font = ImageFont.load_default()

    labels = []
    left_edge = 0
    for col, col_width in zip(columns, column_widths, strict=True):
        offset = gap
        for label, left, right in col:
            row_height = max(left.height, right.height)
            sheet.paste(left, (left_edge + label_width, offset))
            sheet.paste(right, (left_edge + label_width + left.width + gap, offset))
            draw.text((left_edge + 6, offset + 4), label, fill=(0, 0, 0), font=font)
            # A hairline between the pair, so a wide crop is not read as one picture.
            divider = left_edge + label_width + left.width + gap // 2
            draw.line([(divider, offset), (divider, offset + row_height)], fill=divider_shade)
            labels.append(label)
            offset += row_height + gap
        left_edge += col_width
        if left_edge < sheet.width:
            # And one between columns, so a column break is not read as a row.
            draw.line([(left_edge - 1, 0), (left_edge - 1, sheet.height)], fill=divider_shade)
    return sheet, labels


def _vlm_qa_prompt(targets, uncertain, label_by_uuid, tiled=False):
    """The vision-QA prompt for translated ``targets`` and cleanup-``uncertain`` regions.

    ``tiled`` says which picture was sent, because the prompt tells the model where to look.
    Describing two whole pages while sending a sheet of crops is worse than either on its own:
    the model is told to check a layout it cannot see and to find regions by coordinates that
    no longer mean anything.
    """
    regions_metadata = [
        {
            "regionId": label_by_uuid[str(r["id"])],
            "ocrText": r["text"],
            "regionType": _region_type(r),
            "ocrScore": r.get("ocrScore") or r.get("confidence") or 1.0,
            "translatedText": r.get("translatedText") or "",
            "translationScore": r.get("translationScore") or 1.0,
            "x": r["bboxX"],
            "y": r["bboxY"],
            "w": r["bboxW"],
            "h": r["bboxH"],
        }
        for r in targets
    ]
    uncertain_metadata = [
        {
            "regionId": label_by_uuid[str(r["id"])],
            "ocrText": r.get("text") or "",
            "x": r["bboxX"],
            "y": r["bboxY"],
            "w": r["bboxW"],
            "h": r["bboxH"],
        }
        for r in uncertain
    ]
    logger.debug(f"[QA] VLM QA input metadata (regions_metadata):\n{log_payload(regions_metadata)}")

    uncertain_section = ""
    if uncertain_metadata:
        uncertain_section = f"""

UNCERTAIN REGIONS. OCR reported text at these boxes, but the text detector found no lettering
inside them. Look at each box on the original artwork and classify what is really there:
- "dialogue": lettering meant for the reader -- speech, thoughts, narration, captions.
- "sfx": a sound effect or drawn onomatopoeia -- it stays as the artist drew it.
- "background_text": text that is part of the scenery -- signs, book spines, posters, labels,
  logos, screens.
- "not_text": no lettering at all -- artwork, ornaments, patterns, hair, clothing or noise that
  OCR misread as text.
Give one entry per uncertain region in "uncertainChecks", with a one-sentence "reason".

Uncertain regions:
{json.dumps(uncertain_metadata, ensure_ascii=False, indent=2)}"""

    layout = (
        "Given a sheet of regions, one per row: each row is labelled with its region id and shows "
        "that region's artwork from the original Japanese page on the left and the same region "
        "from the English typeset page on the right, separated by a thin grey line. Each crop "
        "takes in the region's balloon and the whole box its English is drawn in, plus a margin of "
        "surrounding artwork so you can see collisions with nearby linework. Text that meets the "
        "edge of a crop is the crop's edge, not the page's. "
        "You are seeing region crops, not the whole page, so judge each region on its own and do "
        "not comment on page-level composition or on anything outside these crops. The sheet may "
        "show rows you are not asked about; answer only for the regions listed below."
        if tiled
        else "Given the original Japanese manga page (left) and the English typeset page (right),"
    )
    return f"""You are an expert Japanese-to-English manga translator and typesetting reviewer. {layout} verify: (1) OCR accuracy by comparing visible Japanese text against transcription, (2) Translation quality and natural English, (3) Typesetting quality — text fitting, overflow, readability.

Each region is identified by its number ("regionId"). Copy that number exactly; do not invent,
renumber or skip regions.

We have seeded each text region with its OCR confidence (ocrScore) and translation confidence (translationScore). Keep these previous scores in mind when evaluating the overall results.

For each region in the provided metadata, evaluate and check if:
1. Text overflows the speech bubble/mask boundaries.
2. Text overlaps with panel borders or other text.
3. Translation flow is awkward, or the English translation does not match the original Japanese text.
4. The OCR transcription was bad/inaccurate:
   - If you can deduce the correct text from the image, flag with ocrBad=true and provide correctedSourceText.
   - If the OCR text is garbage and you CANNOT deduce it or read it, flag needsReOcr=true.
   - If the region is completely unfixable or obscured, flag needsManualIntervention=true.
5. The reading order/bubble sequence is incorrect (flag with orderBad=true and provide suggestedReadingOrderIndex).

Status categories ("qaStatus"):
- "passed": No correction needed. Leave "qaFeedback" empty, or a few words at most.
- "direct_fix": If you have a better translation, output it directly. You must supply "directFix" object with correctedText or suggestedFontSize. You MUST also provide detailed reasoning in "qaFeedback".
{REJECT_SFX_RULE}
- "failed": Major translation error or layout issue requiring a translation/typesetting re-run. Specify "qaFeedback" with detailed correction notes. Your output must be strictly better. Do not send back the exact same text if flagging an error.
{FIT_RULE}

IMPORTANT: "qaFeedback" is only read for "failed" and "direct_fix" regions: there it must explain the problem in detail. For "passed" regions keep it empty or a few words.

IMPORTANT: Every result MUST include both a "directFix" object and an "escalation" object. They are
never omitted. When a field does not apply, send its empty value rather than leaving it out —
empty string for text fields, false for flags, 0 for numbers.
  - "directFix" always carries: correctedText, suggestedFontSize
  - "escalation" always carries: ocrBad, correctedSourceText, needsReOcr, needsManualIntervention,
    orderBad, suggestedReadingOrderIndex, fitOnly
The ocrBad / needsReOcr / needsManualIntervention / orderBad flags described above live inside
"escalation". Describing a problem only in "qaFeedback" prose has no effect — the flags are what
route the fix. In particular, if the OCR text is unreadable, set escalation.needsReOcr to true;
asking for a re-OCR in prose alone will instead re-run the translation over the same bad text.

Region Metadata:
{json.dumps(regions_metadata, ensure_ascii=False, indent=2)}{uncertain_section}

Return ONLY a JSON object of exactly this shape, using exactly these key names:
{{"results": [{{"regionId": "<region number>", "qaStatus": "passed", "qaScore": 0.9, "qaFeedback": "...",
  "directFix": {{"correctedText": "", "suggestedFontSize": 0}},
  "escalation": {{"ocrBad": false, "correctedSourceText": "", "needsReOcr": false,
    "needsManualIntervention": false, "orderBad": false, "suggestedReadingOrderIndex": 0,
    "fitOnly": false}}}}],
 "uncertainChecks": [{{"regionId": "<region number>", "kind": "not_text", "reason": "..."}}]}}
One "results" entry per region in Region Metadata and one "uncertainChecks" entry per uncertain
region (an empty list when there are none). No other text."""


def _vision_asker(
    *, provider, api_key, routing_strategy, image_base64, tiled, qa_regions, uncertain_regions, uuid_by_label
):
    """The vision rung for :func:`fill_coverage`: one model, asked only about what is missing.

    ``None`` as the model is the configured local vision model, which runs without the deadline
    (see :func:`_ask_vlm_with_deadline`). Only valid verdicts about the asked regions come back.
    """
    label_by_uuid = {uuid: label for label, uuid in uuid_by_label.items()}
    regions_by_id = {str(r["id"]): r for r in qa_regions}
    uncertain_by_id = {str(r["id"]): r for r in uncertain_regions}

    def ask(model, missing, missing_uncertain, outcome):
        targets = [regions_by_id[rid] for rid in missing]
        uncertain = [uncertain_by_id[rid] for rid in missing_uncertain]
        prompt = _vlm_qa_prompt(targets, uncertain, label_by_uuid, tiled=tiled)
        if model is None:
            local_vlm_model = os.environ.get("LOCAL_VLM_MODEL", "").strip()
            if not local_vlm_model:
                outcome["no_model"] = True
                return {}, {}
            reply = try_local_vlm_vision(local_vlm_model, prompt, image_base64, QA_VLM_JSON_SCHEMA)
        else:
            # The deadline belongs to the model really called: with no model set that is the
            # provider's default, which _qa_cloud_vlm only resolves inside the call. The answer
            # budget holds one verdict per region asked about (the call's thread copies it).
            with answer_budget(qa_answer_tokens(len(targets) + len(uncertain))):
                reply = _ask_vlm_with_deadline(
                    model or _qa_default_model(provider, "qaVLM") or model,
                    functools.partial(_qa_cloud_vlm, outcome=outcome),
                    provider,
                    api_key,
                    model,
                    prompt,
                    image_base64,
                    routing_strategy,
                    QA_VLM_JSON_SCHEMA,
                    outcome=outcome,
                    provider=provider,
                )
        if logger.isEnabledFor(logging.DEBUG) and reply:
            logger.debug(f"[QA] Raw VLM Response ({model}): {reply}")
        reply = _usable_reply(provider, model, reply, stage="qa_vlm", outcome=outcome)
        parsed = _parse_qa_response(reply)
        if parsed is None:
            if reply:
                outcome["unparseable"] = True
            return {}, {}
        raw_results, raw_checks = parsed
        answers = _unique_by_region(_normalize_qa_items(raw_results, uuid_by_label))
        verdicts = {
            v["regionId"]: v
            for v in _sanitize_qa_results(answers, targets, label=f"VLM {model if model is not None else 'local'}")
        }
        asked_uncertain = set(missing_uncertain)
        checks = {
            c["regionId"]: {**c, "model": model if model is not None else "local"}
            for c in _unique_by_region(_normalize_qa_items(raw_checks, uuid_by_label))
            if c.get("regionId") in asked_uncertain and c.get("kind") in UNCERTAIN_KINDS
        }
        return verdicts, checks

    return ask


def _process_qa_vlm(job_data):
    image_id = job_data["imageId"]
    logger.info(f"[QA] Processing VLM vision QA check for image: {image_id}")

    try:
        backend_url = CALLBACK_URL.replace("/jobs/callback", f"/images/{image_id}")
        chapter_id = job_data.get("chapterId")
        page_id = job_data.get("pageId")
        if page_id:
            backend_url += f"?pageId={page_id}"
            if chapter_id:
                backend_url += f"&chapterId={chapter_id}"
        elif chapter_id:
            backend_url += f"?chapterId={chapter_id}"
        res = requests.get(backend_url, headers=backend_headers())
        if res.status_code != 200:
            logger.error(f"[QA] Failed to get image info: {res.status_code}")
            return
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
        if not ocr_regions:
            logger.warning("[QA] No OCR regions found. Skipping VLM QA.")
            _auto_pass_all(job_data)
            return
    except Exception as e:
        logger.error(f"[QA] Error fetching image details: {e}")
        raise

    # Download original image
    try:
        original_bytes = download_image(image_info)
    except Exception as e:
        logger.error(f"[QA] Error downloading original image: {e}")
        raise

    # Judge exactly the immutable PNG the render callback bound to this QA job. A page-global
    # key could hold another revision's pixels; a job without a binding is a backend bug.
    rendered_bytes = _read_render_artifact(job_data.get("renderArtifact"))

    try:
        # Create side-by-side combined image for VLM comparison
        img1 = Image.open(io.BytesIO(original_bytes)).convert("RGB")
        img2 = Image.open(io.BytesIO(rendered_bytes)).convert("RGB")

        w1, h1 = img1.size
        w2, h2 = img2.size
        combined_width = w1 + w2
        combined_height = max(h1, h2)

        combined_img = Image.new("RGB", (combined_width, combined_height), (255, 255, 255))
        combined_img.paste(img1, (0, 0))
        combined_img.paste(img2, (w1, 0))

        # Save to base64
        combined_buf = io.BytesIO()
        combined_img.save(combined_buf, format="JPEG", quality=85)
        combined_base64 = base64.b64encode(combined_buf.getvalue()).decode("utf-8")

        import time

        from worker.config import ENABLE_QA_AUDIT_CACHE, QA_AUDIT_CACHE_DIR

        if ENABLE_QA_AUDIT_CACHE:
            try:
                os.makedirs(QA_AUDIT_CACHE_DIR, exist_ok=True)
                audit_path = os.path.join(QA_AUDIT_CACHE_DIR, f"{image_id}_{int(time.time())}.jpg")
                combined_img.save(audit_path, format="JPEG", quality=85)
            except Exception as e:
                logger.error(f"[QA] Failed to write QA audit cache image: {e}")
    except Exception as e:
        logger.error(f"[QA] Error combining images: {e}")
        raise

    qa_regions = _translation_qa_regions(ocr_regions)
    uncertain_regions = [r for r in ocr_regions if r.get("qaStatus") == "cleanup_review"]
    # Every region is named by the number the Reader shows for it, never by UUID.
    uuid_by_label = _region_labels(ocr_regions)
    label_by_uuid = {uuid: label for label, uuid in uuid_by_label.items()}

    # Optionally judge a sheet of per-region crop pairs rather than the two whole pages.
    combined_base64, tiled_sheet_sent, skipped = _maybe_tile(
        img1,
        img2,
        qa_regions,
        uncertain_regions,
        label_by_uuid,
        combined_base64,
        crops=bool(job_data.get("qaVisionCrops")),
        skip_uncroppable=bool(job_data.get("qaSkipUncroppable")),
        layer_elements=image_info.get("layerElements"),
    )
    qa_regions, uncertain_regions = _without_skipped(qa_regions, uncertain_regions, skipped)

    provider = job_data.get("qaProvider") or QA_CONFIG.provider
    api_key = QA_CONFIG.resolve_key(provider)
    routing_strategy = job_data.get("routingStrategy") or "lowest-cost"

    ask = _vision_asker(
        provider=provider,
        api_key=api_key,
        routing_strategy=routing_strategy,
        image_base64=combined_base64,
        tiled=tiled_sheet_sent,
        qa_regions=qa_regions,
        uncertain_regions=uncertain_regions,
        uuid_by_label=uuid_by_label,
    )
    local_only = provider in ("ollama", "lmstudio")
    chain: list[str | None] = []
    if provider and not local_only:
        chain = list(_qa_vlm_model_chain(job_data, provider))
    if local_only:
        chain.append(LOCAL)
    if combined_base64 is None:
        chain = []
    judged, checked, vision_record = fill_coverage(
        "vision",
        chain,
        ask,
        [str(r["id"]) for r in qa_regions],
        [str(r["id"]) for r in uncertain_regions],
    )

    results = [judged[str(r["id"])] for r in qa_regions if str(r["id"]) in judged]
    uncertain_checks = [checked[str(r["id"])] for r in uncertain_regions if str(r["id"]) in checked]

    accounting = _qa_accounting(job_data, results, qa_regions, skipped=skipped, stages=[vision_record.as_dict()])

    if not results:
        # Deliberately not auto-passing. Fabricating a pass for every region is what made a failed
        # QA call indistinguishable from a clean page; an empty list tells the backend QA did not
        # run, and it records that instead of a verdict.
        logger.warning("[QA] No usable VLM results — reporting no verdict rather than auto-passing.")

    logger.debug(f"[QA] VLM QA results output:\n{log_payload(results)}")

    # Call backend
    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": image_id,
        "pageId": job_data.get("pageId"),
        "qaResults": results,
        "uncertainChecks": uncertain_checks,
        **accounting,
    }
    from worker.utils.rate_limit import build_cost_payload, format_cost, get_job_costs

    cost_payload = build_cost_payload(get_job_costs())
    if cost_payload:
        callback_payload["cost"] = cost_payload
        # Counted per model so a refusal shows up as a refusal rather than as a flaky
        # provider, and so the manual redo variants have something to measure against.
        refusals = refusal_counts()
        if refusals:
            callback_payload["refusalCounts"] = refusals
        total_estimated_cost = cost_payload.get("estimated_cost")
        total_prompt_tokens = cost_payload["prompt_tokens"]
        total_completion_tokens = cost_payload["completion_tokens"]

        cost_str = format_cost(total_estimated_cost)
        if cost_payload["unknown_calls"]:
            cost_str += f" ({cost_payload['unknown_calls']} of {len(cost_payload['breakdown'])} calls unpriced)"

        logger.info(
            f"[QA] VLM QA job estimated cost: {cost_str} "
            f"(Tokens: in={total_prompt_tokens}, out={total_completion_tokens})"
        )
    try:
        res = requests.post(f"{CALLBACK_URL}/qa", json=callback_payload, headers=backend_headers(), timeout=(5, 30))
        res.raise_for_status()
        mark_settled_by_callback()
        logger.debug(f"[QA] Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"[QA] Failed to post QA callback to backend: {e}")
        raise
