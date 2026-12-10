import concurrent.futures
import contextvars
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
from worker.services.layout import chunk_regions_by_conversation
from worker.services.llm_client import response_format_for
from worker.services.refusal import REFUSED, Verdict, record_refusal_outcome, refusal_counts
from worker.services.region_policy import select_region_action
from worker.services.translation import (
    build_context_string,
    classify_translation,
    is_valid_translation,
    parse_and_validate_batch,
    should_translate_region,
    translate_batch_llm,
    translate_text,
    translation_schema,
)

logger = logging.getLogger(__name__)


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

    def answered_by(entry) -> tuple[str, str]:
        """The (provider, model) that wrote a batch entry, falling back to the pinned model."""
        who = entry.get("_answeredBy") if isinstance(entry, dict) else None
        if who:
            return (str(who[0]), str(who[1]))
        return (job_data.get("tlProvider") or TL_CONFIG.provider, job_data.get("tlModel") or "")

    def tag_answers(mapping, outcome):
        """Stamp each parsed entry with the model that answered, before the chunks are merged."""
        who = outcome.get("answeredBy")
        if mapping and who:
            for entry in mapping.values():
                if isinstance(entry, dict):
                    entry["_answeredBy"] = who
        return mapping

    for r in ocr_regions:
        if r.get("qaStatus") == "rejected":
            # Rejected by QA or the user: not text worth translating. Nothing to send.
            cleanup_skipped.append({"regionId": r["id"], "policyAction": "review", "policyReason": "rejected"})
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

    # Translate unmatched regions
    if unmatched_regions:
        batch_mapping = {}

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

        # Chunks whose every rung refused. The retry pass re-asks the pinned model, so for these
        # it would be spending a call on the model that has already declined; they skip straight
        # to the individual fallback. Written from the worker threads below, hence the set.
        refused_chunk_ids = set()
        # Regions whose chunk came back with no answer *because* it was refused: every model the
        # batch asked declined. They have no item to read a refusal from, so
        # without this they would reach `note_failure` empty-handed and be filed "unavailable" --
        # which re-queues the job, to be refused again. Not in here: a chunk a later rung did
        # answer (an item missing from a real answer is a different failure), and a chunk where a
        # later rung only timed out or was rate-limited -- that one is worth re-queueing.
        declined_region_ids = set()

        def process_chunk(idx, chunk):
            logger.info(
                f"{req_prefix}Processing batch chunk {idx + 1}/{len(unmatched_chunks)} ({len(chunk)} regions)..."
            )
            try:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"{req_prefix}translate_batch_llm input chunk: {chunk}")
                    logger.debug(f"{req_prefix}translate_batch_llm prompt context: {context_str}")

                chunk_outcome = {}
                batch_res = translate_batch_llm(
                    chunk,
                    context_str,
                    translation_schema(refusal_fields),
                    request_id=request_id,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    provider=provider,
                    llm_model=tl_model,
                    routing_strategy=routing_strategy,
                    use_fallback_models=use_fallback_models,
                    last_outcome=chunk_outcome,
                )
                if chunk_outcome.get("refused"):
                    refused_chunk_ids.update(r["id"] for r in chunk)
                if chunk_outcome.get("declined") and not batch_res:
                    declined_region_ids.update(r["id"] for r in chunk)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(f"{req_prefix}translate_batch_llm output: {batch_res}")

                return tag_answers(parse_and_validate_batch(batch_res, chunk), chunk_outcome)
            except Exception as e:
                logger.error(f"{req_prefix}Standard batch translation failed for chunk {idx + 1}: {e}")
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=CLOUD_CONCURRENCY) as executor:
            futures = {
                executor.submit(contextvars.copy_context().run, process_chunk, idx, chunk): chunk
                for idx, chunk in enumerate(unmatched_chunks)
            }
            for future in concurrent.futures.as_completed(futures):
                chunk_mapping = future.result()
                if chunk_mapping:
                    for rid, trans in chunk_mapping.items():
                        batch_mapping[rid] = trans

        failed_batch_regions = []
        # Regions the model would not translate, and regions it said it could not read. Both are
        # invalid translations, but they want different routing, so they are tracked apart.
        unreadable_region_ids = set()
        # Validate output for each unmatched region
        for r in unmatched_regions:
            rid = r["id"]
            translated = batch_mapping.get(rid)

            translated_text = None
            if isinstance(translated, dict):
                translated_text = translated.get("translatedText")
            elif isinstance(translated, str):
                translated_text = translated

            # A refusal inside a well-formed batch JSON is the shape this project actually gets:
            # all eight refusals in the corpus were stored as item translations. Nothing
            # structural can see them -- the envelope parses, the item has its id, the string is
            # non-empty -- so the ladder above never fired and the same model was asked again by
            # the retry pass and a third time per region. Classify the item itself.
            # A declared refusal (the refusalFields setting) outranks every shape rule: the model said
            # so itself, and it came with its own reason, which no amount of shape-matching can
            # supply. Read before the `translated_text` gate below, because a refusing item
            # carries an empty translation -- left to that gate it would reach `note_failure`
            # with no reason and be filed as "unavailable", which re-queues the whole job.
            #
            # `refused` alongside a usable translation is a model hedging, not declining. The
            # translation is kept and the reason recorded as a note: throwing away work the model
            # actually did, because it also ticked a box, would be the same mistake in reverse.
            declared = isinstance(translated, dict) and translated.get("refused") is True
            declared_reason = (translated.get("refusalReason") or "").strip() if isinstance(translated, dict) else ""
            if declared and not translated_text:
                note_failure(rid, None, reason="refused")
                failed_batch_regions.append(r)
                refused_chunk_ids.add(rid)
                # Only the model's own words go here: the Reader quotes this as "the model's
                # stated reason". A sentence of ours in that position would be put in the model's
                # mouth, and the UI already reads correctly when there is no reason at all.
                if declared_reason:
                    refusal_details[rid] = declared_reason
                record_refusal_outcome(
                    *answered_by(translated),
                    Verdict(REFUSED, "declared_refusal", declared_reason[:200]),
                    stage="batch_item",
                )
                logger.warning(
                    f"{req_prefix}Region {rid} was declined by the model through the refusal "
                    f"channel; skipping the retry pass on the same model."
                )
                continue
            if declared and translated_text:
                logger.info(
                    f"{req_prefix}Region {rid} came back marked refused but with a translation; "
                    "keeping the translation and recording the reason as a note."
                )
                refusal_details[rid] = declared_reason

            verdict = classify_translation(translated_text) if translated_text else None
            if verdict is not None and not verdict.usable:
                # Counted like a declared refusal, or the arm without the refusal field -- where every
                # refusal arrives as prose -- would look as if it refused nothing.
                record_refusal_outcome(*answered_by(translated), verdict, stage="batch_item")
                note_failure(rid, translated_text, reason=verdict.outcome)
                failed_batch_regions.append(r)
                if verdict.unreadable:
                    # The model read the source and could not decipher it. Another model reads
                    # the same OCR text, so neither the retry pass nor the individual fallback
                    # has anything new to offer; measured over the corpus, every one of these
                    # sits on OCR output that is genuinely noise. Re-OCR or a person is the
                    # remedy, and that is the operator's call.
                    unreadable_region_ids.add(rid)
                    logger.warning(
                        f"{req_prefix}Region {rid} came back unreadable "
                        f"(reason={verdict.reason}); not re-routing it to another model."
                    )
                else:
                    refused_chunk_ids.add(rid)
                    logger.warning(
                        f"{req_prefix}Region {rid} was refused inside the batch response "
                        f"(reason={verdict.reason}); skipping the retry pass on the same model."
                    )
                continue

            # Run sanity check
            if translated_text and is_valid_translation(r["text"], translated_text, request_id=request_id):
                resolved_translations[rid] = translated
            else:
                declined = not translated_text and rid in declined_region_ids
                note_failure(rid, translated_text, reason="refused" if declined else None)
                failed_batch_regions.append(r)

        # 3. Retry failed items
        #
        # Only the ones that *failed*. A region whose chunk was refused at every rung is left to
        # the individual fallback below: this pass asks the pinned model again, which is the model
        # that declined. Re-asking it was most of the cost of a refused page -- the same model was
        # asked once for the batch, once here, and once more per region.
        LOCAL_AI_MAX_BATCH_RETRIES = 1
        retryable_regions = [
            r for r in failed_batch_regions if r["id"] not in refused_chunk_ids and r["id"] not in unreadable_region_ids
        ]
        # Regions that skipped the retry pass are unresolved from the start, not resolved. Keeping
        # this outside the retry block is what lets a page whose every chunk refused still reach
        # the individual fallback below -- the rung most likely to answer, since it asks about one
        # region at a time.
        still_failed_regions = [
            r for r in failed_batch_regions if r["id"] in refused_chunk_ids and r["id"] not in unreadable_region_ids
        ]
        if len(retryable_regions) < len(failed_batch_regions):
            logger.info(
                f"{req_prefix}Skipping the retry pass for "
                f"{len(failed_batch_regions) - len(retryable_regions)} region(s) whose model refused: "
                "going straight to the individual fallback."
            )
        if failed_batch_regions and retryable_regions:
            from worker.services.translation import wait_for_cooldown

            wait_for_cooldown(provider)
            logger.info(f"{req_prefix}Retry pass 1")
            logger.info(
                f"{req_prefix}Retrying {len(retryable_regions)} failed items in batch (max {LOCAL_AI_MAX_BATCH_RETRIES} retry pass)..."
            )
            retry_chunks = chunk_regions_by_conversation(retryable_regions, conversations, max_batch_size)

            def process_retry_chunk(idx, r_chunk):
                logger.info(
                    f"{req_prefix}Processing retry batch chunk {idx + 1}/{len(retry_chunks)} ({len(r_chunk)} regions)..."
                )
                try:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"{req_prefix}Retry translate_batch_llm input chunk: {r_chunk}")

                    retry_outcome = {}
                    retry_res = translate_batch_llm(
                        r_chunk,
                        context_str,
                        translation_schema(refusal_fields),
                        request_id=request_id,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        provider=provider,
                        llm_model=tl_model,
                        routing_strategy=routing_strategy,
                        use_fallback_models=use_fallback_models,
                        last_outcome=retry_outcome,
                    )
                    if retry_outcome.get("refused"):
                        # The individual fallback below then starts a rung down rather than asking
                        # the model that has now declined this text twice.
                        refused_chunk_ids.update(r["id"] for r in r_chunk)
                    if retry_outcome.get("declined") and not retry_res:
                        declined_region_ids.update(r["id"] for r in r_chunk)
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(f"{req_prefix}Retry translate_batch_llm output: {retry_res}")

                    return tag_answers(parse_and_validate_batch(retry_res, r_chunk), retry_outcome)
                except Exception as e:
                    logger.error(f"{req_prefix}Retry batch chunk {idx + 1} translation failed: {e}")
                    return None

            retry_mapping = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=CLOUD_CONCURRENCY) as executor:
                futures = {
                    executor.submit(contextvars.copy_context().run, process_retry_chunk, idx, r_chunk): r_chunk
                    for idx, r_chunk in enumerate(retry_chunks)
                }
                for future in concurrent.futures.as_completed(futures):
                    r_chunk_mapping = future.result()
                    if r_chunk_mapping:
                        for rid, trans in r_chunk_mapping.items():
                            retry_mapping[rid] = trans

            for r in retryable_regions:
                rid = r["id"]
                translated = retry_mapping.get(rid)

                translated_text = None
                if isinstance(translated, dict):
                    translated_text = translated.get("translatedText")
                elif isinstance(translated, str):
                    translated_text = translated

                if translated_text and is_valid_translation(r["text"], translated_text, request_id=request_id):
                    resolved_translations[rid] = translated
                else:
                    # The retry pass sends the schema in force too, so this model can declare a
                    # refusal of its own. Say so: filed as "unavailable" instead -- which is what
                    # an empty answer defaults to -- a page whose every region was declined here
                    # would be re-queued through RQ and walk the whole ladder again. The region
                    # still goes on to the individual fallback either way, which is a different
                    # model and so worth asking.
                    if isinstance(translated, dict) and translated.get("refused") is True:
                        declared = (translated.get("refusalReason") or "").strip()
                        record_refusal_outcome(
                            *answered_by(translated),
                            Verdict(REFUSED, "declared_refusal", declared[:200]),
                            stage="batch_retry_item",
                        )
                        note_failure(rid, None, reason="refused")
                        declared = (translated.get("refusalReason") or "").strip()
                        if declared:
                            refusal_details[rid] = declared
                        logger.warning(
                            f"{req_prefix}Region {rid} was declined by the retry model through the "
                            "refusal channel; leaving it to the individual fallback."
                        )
                    else:
                        verdict = classify_translation(translated_text) if translated_text else None
                        if verdict is not None and not verdict.usable:
                            record_refusal_outcome(*answered_by(translated), verdict, stage="batch_retry_item")
                        declined = not translated_text and rid in declined_region_ids
                        note_failure(rid, translated_text, reason="refused" if declined else None)
                    still_failed_regions.append(r)

        # 4. Individual fallback for still-failed regions
        if still_failed_regions and use_fallback_models:
            from worker.services.translation import wait_for_cooldown

            wait_for_cooldown(provider)
            logger.info(f"{req_prefix}Individual fallback")
            logger.info(
                f"{req_prefix}Falling back to individual translation for {len(still_failed_regions)} regions (attempt 3/3)..."
            )
            for r in still_failed_regions:
                rid = r["id"]
                text = r["text"]
                lang = r["detectedLanguage"]

                translated = translate_text(
                    text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    request_id=request_id,
                    use_fallback_models=use_fallback_models,
                    provider=job_data.get("tlProvider"),
                    model=job_data.get("tlModel"),
                    context_str=context_str,
                    # If the pinned model refused this region's chunk, start a rung down.
                    # Otherwise this pass asks it a third time about the same text.
                    start_at_fallback=rid in refused_chunk_ids,
                )
                if translated and is_valid_translation(text, translated, request_id=request_id):
                    resolved_translations[rid] = {
                        "translatedText": translated,
                        "translationNotes": "Individual translation fallback",
                        "emotion": "",
                        "tone": "",
                    }
                else:
                    logger.warning(f"{req_prefix}Giving up on '{text}' after 3 attempts.")
                    # Keep the reason the earlier pass established. A refused region reaches here
                    # with nothing to show, and filing that as "unavailable" would re-queue the
                    # whole job -- the exact cost this routing exists to remove.
                    note_failure(rid, translated, reason=failure_reasons.get(rid))
                    resolved_translations[rid] = None

    # Resolve which model actually served this job. TL_CONFIG is the process-wide default
    # frozen at import time, so reporting it here described the worker's configuration rather
    # than the run -- a page translated by the model the job asked for was still recorded as
    # whatever the worker happened to be configured with. The per-call cost records carry the
    # real provider/model, so prefer those, then what the job requested, then the default.
    # Note: when per-region fallback retries fired, several calls are recorded and the last
    # one is attributed to every region; true per-region provenance would need threading the
    # model through resolved_translations.
    job_costs = get_job_costs()
    last_call = job_costs[-1] if job_costs else {}
    resolved_provider = last_call.get("provider") or job_data.get("tlProvider") or TL_CONFIG.provider
    resolved_model = last_call.get("model") or job_data.get("tlModel") or TL_CONFIG.llm_model
    model_identifier = f"{resolved_provider}/{resolved_model}"

    # Only translation targets are in the callback. Source-preserved, rejected and quality-filtered
    # regions are listed under `policy.skipped` instead. Unreviewed candidates deliberately remain:
    # the coordinator creates their layer elements, then visual QA can reject SFX/gibberish and
    # re-render the page without them.
    translations = []
    for r in unmatched_regions:
        rid = r["id"]
        text = r["text"]
        lang = r["detectedLanguage"]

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

        translations.append(
            {
                "regionId": rid,
                "translatedText": translated_text,
                "translationFailed": (translated_text is None),
                # Why it failed, for the Reader. "refused" means the model declined; the detail is
                # the model's own words when it gave them. Carried only when there is no text, so a
                # hedged refusal that still translated reports nothing to worry the user with.
                "failureReason": (failure_reasons.get(rid) if translated_text is None else None),
                "refusalDetail": (refusal_details.get(rid) if translated_text is None else None),
                "translationNotes": notes,
                "emotion": emotion,
                "tone": tone,
                "translationScore": translation_score,
                "modelIdentifier": model_identifier,
                "confidence": translation_score,
            }
        )
        logger.info(f"{req_prefix}Final: '{text}' ({lang}) -> '{translated_text}' (failed={translated_text is None})")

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
        if unavailable:
            raise RuntimeError(
                f"No region produced a translation and {len(unavailable)} of {failed_count} got no "
                "answer at all (provider timeout, rate limit or malformed response) — retrying"
            )
        logger.warning(
            f"{req_prefix}No region produced a translation ({failed_count} of {len(translations)}), "
            "all rejected on content — reporting to the backend as a warning"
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
    outcomes = dict.fromkeys(("translated", "refused", "unreadable", "unavailable", "rejected"), 0)
    for entry in translations:
        if not entry.get("translationFailed"):
            outcomes["translated"] += 1
        else:
            reason = failure_reasons.get(entry["regionId"]) or "unavailable"
            outcomes[reason if reason in outcomes else "rejected"] += 1
    primary_provider = job_data.get("tlProvider") or TL_CONFIG.provider
    primary_model = job_data.get("tlModel") or resolved_model
    callback_payload["refusalAb"] = {
        "channel": "on" if refusal_fields else "off",
        "tlProvider": primary_provider,
        "tlModel": primary_model,
        "useFallbackModels": bool(job_data.get("useFallbackModels", True)),
        "responseFormat": response_format_for(primary_provider, primary_model),
        "regions": len(translations),
        "outcomes": outcomes,
        "refusals": refusal_counts(),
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
        logger.info(f"{req_prefix}Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"{req_prefix}Failed to post callback to backend: {e}")
        raise
