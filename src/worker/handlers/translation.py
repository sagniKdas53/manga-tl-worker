import logging
import uuid

import requests

from worker.config import (
    CALLBACK_URL,
    CLOUD_CONCURRENCY,
    TL_CONFIG,
    backend_headers,
    redis_client,
)
from worker.services.job_outcome import mark_settled_by_callback
from worker.services.layout import chunk_regions_by_conversation
from worker.services.llm_client import ProviderParked, provider_park_remaining, response_format_for
from worker.services.refusal import refusal_counts
from worker.services.region_policy import SETTLED_NOT_DIALOGUE, select_region_action
from worker.services.retired_models import live_chain, without_retired
from worker.services.translation import (
    build_context_string,
    resolve_fallback_target,
    should_translate_region,
    translate_bare,
    translate_batch_llm,
    translation_schema,
)
from worker.services.translation_recovery import Ladder, Settings, ordinary_alternates, refusal_alternates

logger = logging.getLogger(__name__)


def _parked_for(provider, unavailable, failed_count, states) -> float:
    """Seconds to defer this page for, or 0 to fail it the ordinary way (refusal plan §5).

    Only when every failed region got no answer, and no request for any of them went out because
    each route it had was on a provider already parked after a rejected key. A key rejected during
    this run is not deferred: that is a new failure with a reason a person has to act on. A page
    where some region was declined or answered is not deferred either: it has work to report.
    """
    if not unavailable or len(unavailable) != failed_count:
        return 0.0
    remaining = []
    for rid in unavailable:
        state = states.get(rid)
        stages = state.stages if state is not None else []
        if not stages or any(stage.get("result") != "operational:auth_parked" for stage in stages):
            return 0.0
        # A pinned model's rejected key parks only its pin, and a credential failover runs on
        # another provider, so each route is looked up under its own provider and model.
        remaining.extend(
            provider_park_remaining(stage.get("provider") or provider, stage.get("model")) for stage in stages
        )
    # The page can run again once any of its routes is free.
    return min(remaining)


def process_translation(job_data):
    from worker.utils.rate_limit import get_job_costs

    image_id = job_data.get("imageId")
    page_id = job_data.get("pageId")
    request_id = str(uuid.uuid4())[:8]
    req_prefix = f"[{request_id}] "

    source_lang = job_data.get("sourceLanguage", "ja").strip().lower()
    target_lang = job_data.get("targetLanguage", "en").strip().lower()

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"{req_prefix}Translation Inputs: job_data={job_data}")

    page_num = job_data.get("pageNumber")
    chapter_num = job_data.get("chapterNumber")
    queue_len = redis_client.llen("queue:translation")

    progress_str = ""
    if page_num is not None:
        progress_str = f" | Page {page_num}"
        if chapter_num is not None:
            progress_str += f" of Chapter {chapter_num}"
        progress_str += f" (Queue: {queue_len} remaining)"

    logger.info(
        f"{req_prefix}Processing translation for page: {page_id or image_id} ({source_lang} -> {target_lang}){progress_str}"
    )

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
            raise Exception(f"Failed to get page/image info: {res.status_code}")
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
        conversations = image_info.get("conversations", [])
    except Exception as e:
        logger.error(f"{req_prefix}Error fetching image details: {e}")
        raise

    # Region policy remains provenance for the canonical scene.  It does not suppress the
    # established OCR → translation → visual-QA pipeline: ordinary unreviewed dialogue and
    # candidate SFX must reach QA so QA can reject/hide only the elements it identifies.
    #
    # Explicit source-preserving user choices remain authoritative: they are omitted from provider
    # work and the callback because the legacy backend would otherwise create a visible layer
    # element for pixels the user chose to preserve/explain. Rejected regions and unusable OCR
    # targets are omitted the same way; all three are listed under `policy.skipped`.
    resolved_translations = {}
    unmatched_regions = []
    policy_skipped = {}
    cleanup_skipped = []
    failure_reasons = {}
    # The job's own `refusalFields` setting, read when it was queued. Absent (an older backend)
    # means off, which is also the default.
    refusal_fields = bool(job_data.get("refusalFields"))
    # Why a region has no translation, in words meant for a person: the model's own reason when it
    # declared one, otherwise the classifier's. Reported to the backend so the Reader can say the
    # model declined rather than leaving the user to guess at the app or the provider.
    refusal_details = {}

    def note_failure(region_id, answer, reason=None):
        """Why this region has no translation. The reason decides whether the job is re-queued.

        Only "unavailable" -- nothing came back at all -- is worth another attempt; see the
        AUDIT-B13 note below. A refusal must never be filed as "unavailable": that is what bought
        a deterministic refusal three more RQ attempts, each running the whole ladder again. It
        has to be said explicitly, because a refusal now arrives as *no answer* from
        `try_cloud_ai`, so the answer being empty no longer means the provider was silent.
        """
        failure_reasons[region_id] = reason or ("rejected" if answer else "unavailable")

    for r in ocr_regions:
        if r.get("qaStatus") in SETTLED_NOT_DIALOGUE:
            # Rejected by QA or the user, or a sound effect QA already ruled stays as drawn: not text
            # worth translating, so nothing to send. A sound effect used to be translated again on
            # every QA retry, and the backend drew the new English over the artwork until the next
            # QA pass hid it again -- one region was hidden six times in one chapter (2026-12-15).
            # "Keep the translation" in the Reader clears the verdict, and the region is translated
            # again from then on.
            cleanup_skipped.append({"regionId": r["id"], "policyAction": "review", "policyReason": r.get("qaStatus")})
            continue
        # A cleanup_review region (cleanup found no glyphs) is translated like any other. The
        # backend keeps its element hidden until vision QA says what is really there: dialogue
        # is shown over the untouched source, a sign or artwork is rejected and stays hidden.
        policy = select_region_action(r.get("regionType") or r.get("region_type"), r.get("user_override"))
        r["policyAction"] = policy.action
        r["policyReason"] = policy.reason
        if policy.user_override in {"preserve", "explain"}:
            policy_skipped[r["id"]] = policy
        elif not should_translate_region(r):
            # An unusable OCR target (too small, unreadable): no provider work, and absent from the
            # translations. The backend gives every region missing from the callback a hidden,
            # textless row (coordinator.rs `add_untranslated_region_rows`); sending the source text
            # back as its "translation", as this once did, drew Japanese over the Japanese.
            cleanup_skipped.append({"regionId": r["id"], "policyAction": "review", "policyReason": "quality-filter"})
        else:
            unmatched_regions.append(r)

    if policy_skipped:
        logger.info(
            f"{req_prefix}Explicitly source-preserved {len(policy_skipped)}/{len(ocr_regions)} regions before translation: "
            + ", ".join(
                f"{policy.kind}:{policy.action}:{region_id[:8]}" for region_id, policy in policy_skipped.items()
            )
        )
    if cleanup_skipped:
        logger.info("%sSkipping %d rejected or unusable region(s)", req_prefix, len(cleanup_skipped))

    translation_chunk_count = 0
    # Which model answered each region, and in which context mode: the actual responder, per
    # region. The primary is the job's own pin, never derived from the last cost row.
    answered = {}
    ladder_states = {}
    recovery_metrics = None
    primary_model = job_data.get("tlModel") or TL_CONFIG.llm_model or ""
    refusal_list = refusal_alternates(job_data)

    # Translate unmatched regions
    if unmatched_regions:
        provider = job_data.get("tlProvider") or TL_CONFIG.provider
        tl_model = job_data.get("tlModel")
        routing_strategy = job_data.get("routingStrategy") or "lowest-cost"
        use_fallback_models = job_data.get("useFallbackModels", True)
        local_only = provider in ("ollama", "lmstudio")
        max_batch_size = 5 if local_only else 8

        logger.info(f"{req_prefix}Batch size set to {max_batch_size} (local_only={local_only})")

        # Build context string
        import json

        context_str = build_context_string(image_info)

        # Prompt context may repeat only selected targets. OCR records remain in the backend and
        # policy callback metadata, never as raw skipped entries in a provider request.
        page_manifest_entries = [
            {
                "id": r["id"],
                "regionType": r.get("regionType") or r.get("region_type") or "speech",
                "readingOrder": r.get("bubbleReadingOrder") or 0,
                "conversationGroup": r.get("conversationId") or None,
                "text": r["text"],
            }
            for r in unmatched_regions
        ]
        page_manifest_str = json.dumps(page_manifest_entries, ensure_ascii=False, indent=2)
        manifest_context = (
            f"Selected Translation Target Manifest (for conversational flow and context):\n{page_manifest_str}\n---\n"
        )
        context_str = manifest_context + context_str

        # Chunk regions respecting conversation grouping
        unmatched_chunks = chunk_regions_by_conversation(unmatched_regions, conversations, max_batch_size)
        translation_chunk_count = len(unmatched_chunks)
        schema = translation_schema(refusal_fields)
        primary_model = tl_model or TL_CONFIG.llm_model or ""
        refusal_list = refusal_alternates(job_data)
        ordinary_list = ordinary_alternates(
            job_data,
            provider,
            primary_model,
            resolve_fallback_target(provider, primary_model, TL_CONFIG.resolve_key(provider), use_fallback_models)
            if use_fallback_models
            else None,
        )
        # Model sync: a model the provider has retired is not asked while another is configured.
        # A retired primary hands its place to the first live fallback; retired alternates go.
        refusal_list = without_retired(provider, refusal_list)
        if use_fallback_models:
            chain = live_chain(provider, [primary_model, *ordinary_list], stage="Translation", req_prefix=req_prefix)
            primary_model, ordinary_list = chain[0], chain[1:]

        def credential_failover():
            """The authorized cross-provider failover, asked only once the pinned key is parked."""
            target = resolve_fallback_target(
                provider, primary_model, TL_CONFIG.resolve_key(provider), use_fallback_models, req_prefix
            )
            if target and target[0] != provider:
                return (target[0], target[2])
            return None

        def call_batch(regions, model, outcome):
            return translate_batch_llm(
                regions,
                context_str,
                schema,
                request_id=request_id,
                source_lang=source_lang,
                target_lang=target_lang,
                provider=model[0],
                llm_model=model[1],
                routing_strategy=routing_strategy,
                last_outcome=outcome,
            )

        def call_bare(region, model, outcome):
            return translate_bare(
                region["id"],
                region["text"],
                provider=model[0],
                model=model[1],
                source_lang=source_lang,
                target_lang=target_lang,
                response_schema=schema,
                request_id=request_id,
                routing_strategy=routing_strategy,
                outcome=outcome,
            )

        logger.info(
            f"{req_prefix}Refusal ladder: primary={provider}/{primary_model or '-'} "
            f"fallbacks={'on' if use_fallback_models else 'off'} refusal_alternates={len(refusal_list)} "
            f"ordinary_alternates={len(ordinary_list)}"
        )
        ladder = Ladder(
            Settings(
                provider=provider,
                primary=primary_model,
                use_fallback_models=bool(use_fallback_models),
                refusal_alternates=refusal_list,
                ordinary=ordinary_list,
                credential_failover=credential_failover if use_fallback_models else None,
                response_schema=schema,
                context_str=context_str,
                source_lang=source_lang,
                target_lang=target_lang,
                routing_strategy=routing_strategy,
                max_batch_size=max_batch_size,
                request_id=request_id,
                concurrency=CLOUD_CONCURRENCY,
            ),
            unmatched_regions,
            unmatched_chunks,
            call_batch=call_batch,
            call_bare=call_bare,
        )
        ladder_states = ladder.run()
        for rid, state in ladder_states.items():
            if state.accepted is not None:
                resolved_translations[rid] = state.accepted
                answered[rid] = state
                if state.stated_reason:
                    # A hedged refusal that still translated: kept as a note, not a failure.
                    refusal_details[rid] = state.stated_reason
            else:
                resolved_translations[rid] = None
                note_failure(rid, None, reason=state.failure or "unavailable")
                if state.stated_reason:
                    # Only the model's own words: the Reader quotes this as its stated reason.
                    refusal_details[rid] = state.stated_reason
        recovery_metrics = ladder.metrics()

    # Only translation targets are in the callback. Source-preserved, rejected and quality-filtered
    # regions are listed under `policy.skipped` instead. Unreviewed candidates deliberately remain:
    # the coordinator creates their layer elements, then visual QA can reject SFX/gibberish and
    # re-render the page without them.
    primary_provider = job_data.get("tlProvider") or TL_CONFIG.provider
    translations = []
    for r in unmatched_regions:
        rid = r["id"]

        translated = resolved_translations.get(rid)

        translated_text = None
        notes = ""
        emotion = ""
        tone = ""
        translation_score = 1.0
        if isinstance(translated, dict):
            translated_text = translated.get("translatedText")
            notes = translated.get("translationNotes", "")
            emotion = translated.get("emotion", "")
            tone = translated.get("tone", "")
            translation_score = float(translated.get("translationScore", 1.0))
        elif isinstance(translated, str):
            translated_text = translated

        state = answered.get(rid)
        translations.append(
            {
                "regionId": rid,
                "translatedText": translated_text,
                "translationFailed": (translated_text is None),
                "answeredBy": "/".join(state.answered_by) if state and state.answered_by else None,
                "contextMode": state.accepted_mode if state else None,
                "recoveryStage": state.accepted_stage if state else None,
                # Why it failed, for the Reader. "refused" means the model declined; the detail is
                # the model's own words when it gave them. Carried only when there is no text, so a
                # hedged refusal that still translated reports nothing to worry the user with.
                "failureReason": (failure_reasons.get(rid) if translated_text is None else None),
                "refusalDetail": (refusal_details.get(rid) if translated_text is None else None),
                "translationNotes": notes,
                "emotion": emotion,
                "tone": tone,
                "translationScore": translation_score,
                "modelIdentifier": (
                    "/".join(state.answered_by)
                    if state and state.answered_by
                    else f"{primary_provider}/{primary_model}"
                ),
                "confidence": translation_score,
            }
        )
        logger.info(
            f"{req_prefix}Region {rid}: failed={translated_text is None} "
            f"reason={failure_reasons.get(rid) if translated_text is None else '-'}"
        )

    # Check if all translations failed
    failed_count = sum(1 for t in translations if t.get("translationFailed"))
    all_failed = failed_count > 0 and failed_count == len(translations)

    # AUDIT-B13 and manga-tl#312. Retry only when another attempt could answer differently, and
    # decide that *before* the callback.
    #
    # A region rejected on content is not worth re-asking: by this line it has had three attempts
    # (batch, batch retry, then an individual call through the fallback models). A region that got
    # no answer at all is worth re-asking, because what stopped it was a timeout, a 429, a 5xx or a
    # malformed response, and that clears.
    #
    # This used to post the callback first and raise afterwards. The backend answers an all-failed
    # callback by marking the job COMPLETED ("No translatable text"), so the retry that followed was
    # refused with a 409 as a stale attempt, and the page ended looking finished with nothing on it.
    # Raising first leaves the job PROCESSING, so `rq_tasks` can re-queue it as the next attempt,
    # or mark it FAILED with this reason once the attempts run out.
    if all_failed:
        unavailable = [
            rid
            for rid, reason in failure_reasons.items()
            if reason == "unavailable" and resolved_translations.get(rid) is None
        ]
        parked_for = _parked_for(primary_provider, unavailable, failed_count, ladder_states)
        if parked_for:
            # §5: nothing could even be sent, because the only routes are on a provider whose key
            # was already parked. Wait the park out without spending an attempt.
            raise ProviderParked(primary_provider, parked_for)
        # A re-run sends every region again, including one whose reply was lost after sending
        # and may have been charged. With any such region, report the page instead; the user
        # retries the stage if they choose.
        lost = [rid for rid, reason in failure_reasons.items() if reason == "delivery_uncertain"]
        if unavailable and not lost:
            raise RuntimeError(
                f"No region produced a translation and {len(unavailable)} of {failed_count} got no "
                "answer at all (provider timeout, rate limit or malformed response) — retrying"
            )
        logger.warning(
            f"{req_prefix}No region produced a translation ({failed_count} of {len(translations)}), "
            "none worth re-asking (a content verdict, or a reply lost after sending) — reporting to the "
            f"backend as a warning ({len(unavailable)} unanswered, {len(lost)} lost after sending)"
        )

    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": image_id,
        "pageId": page_id,
        "translations": translations,
        "allFailed": all_failed,
        "failedCount": failed_count,
        "totalCount": len(translations),
        "policy": {
            "selectedTargetIds": [r["id"] for r in unmatched_regions],
            "skipped": [
                {"regionId": region_id, **policy.callback_fields()} for region_id, policy in policy_skipped.items()
            ]
            + cleanup_skipped,
            "translationChunkCount": translation_chunk_count,
        },
    }

    # One record per translation run for the refusal-channel A/B, sent on every run -- a run that
    # refused nothing is the result that matters most, and it used to send nothing. Final outcomes
    # are counted as well as refusals: an arm whose answers could not be read would otherwise look
    # perfect, since nothing unreadable is ever counted as refused.
    outcomes = dict.fromkeys(("translated", "refused", "unreadable", "unavailable", "rejected", "provider_blocked"), 0)
    for entry in translations:
        if not entry.get("translationFailed"):
            outcomes["translated"] += 1
        else:
            reason = failure_reasons.get(entry["regionId"]) or "unavailable"
            if reason == "delivery_uncertain":
                # Operational, like "unavailable"; the A/B table has no column of its own for it.
                reason = "unavailable"
            outcomes[reason if reason in outcomes else "rejected"] += 1
    callback_payload["refusalAb"] = {
        "channel": "on" if refusal_fields else "off",
        "tlProvider": primary_provider,
        "tlModel": primary_model,
        "useFallbackModels": bool(job_data.get("useFallbackModels", True)),
        "responseFormat": response_format_for(primary_provider, primary_model),
        "regions": len(translations),
        "outcomes": outcomes,
        "refusals": refusal_counts(),
        # The refusal alternates this run could use, in order, and what the ladder did: initial
        # declines, actual dispatches by stage (skipped rungs apart), mutually exclusive recovery
        # outcomes and each region's attempts. Ids and codes only.
        "refusalAlternates": refusal_list,
        "recovery": recovery_metrics,
    }

    from worker.utils.rate_limit import build_cost_payload, format_cost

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
            f"{req_prefix}Translation job estimated cost: {cost_str} "
            f"(Tokens: in={total_prompt_tokens}, out={total_completion_tokens})"
        )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"{req_prefix}Translation Outputs: callback_payload={callback_payload}")
    try:
        res = requests.post(
            f"{CALLBACK_URL}/translation", json=callback_payload, headers=backend_headers(), timeout=(5, 30)
        )
        res.raise_for_status()
        mark_settled_by_callback()
        logger.info(f"{req_prefix}Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"{req_prefix}Failed to post callback to backend: {e}")
        raise
