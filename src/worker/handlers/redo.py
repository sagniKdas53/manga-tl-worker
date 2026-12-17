import uuid

import cv2
import numpy as np
import requests

from worker.config import CALLBACK_URL, backend_headers, logger
from worker.services.ocr import perform_redo_ocr
from worker.services.retired_models import live_chain, without_retired
from worker.services.translation import (
    build_context_string,
    resolve_fallback_target,
    translate_bare,
    translate_batch_llm,
    translation_schema,
)
from worker.services.translation_recovery import (
    BARE,
    FULL,
    Ladder,
    Settings,
    eligible_alternate,
    ordinary_alternates,
    refusal_alternates,
)
from worker.utils.image import download_image
from worker.utils.text import detect_language

# Bounds on what one region's retranslation carries of its page: enough to read a balloon's
# neighbours, not a second copy of the page translation's prompt.
_PAGE_CONTEXT_REGIONS = 40
_PAGE_CONTEXT_CHARS = 200

# Settled as not-for-translation; they would only add noise to the context.
_NOT_DIALOGUE = {"reject_sfx", "rejected"}


def _truthy(value):
    """A flag that may arrive as a JSON bool or as a query-string string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def page_context_for_region(image_info, region_id):
    """What a single region's retranslation should know about its page.

    The page translation sends every region together, in reading order, with the series and
    previous-page context. A region redo used to send its text alone, so a fragment such as
    「右の中はっひたちょね」 came back as a free-standing line ("we weren't meant to be") where
    the balloon it finishes means "I'd never have had anything to do with it". This gives the redo
    the same series context plus the rest of the page, each line with its current translation,
    so the region is translated as part of the page it sits on.
    """
    context = build_context_string(image_info)
    region = next((r for r in image_info.get("ocrRegions") or [] if r.get("id") == region_id), None)
    pieces = ((region or {}).get("ownershipProvenance") or {}).get("mergedTexts") or []
    pieces = [p.strip() for p in pieces if isinstance(p, str) and p.strip()]
    if len(pieces) > 1:
        # A merged block (Reader "Merge regions"): the backend joined the pieces in geometric
        # reading order, which is right for ordinary layouts but not always, and the person who
        # merged them may not read the language. Show the pieces and let the model reorder.
        context += (
            f"The Text below was joined from {len(pieces)} OCR fragments of one text block, in "
            "estimated reading order: | " + " | ".join(pieces) + " |. If the joined text does not "
            "read naturally in that order, translate it in the order that makes sense.\n"
        )
    others = [
        r
        for r in image_info.get("ocrRegions") or []
        if r.get("id") != region_id and (r.get("text") or "").strip() and r.get("qaStatus") not in _NOT_DIALOGUE
    ]
    others.sort(key=lambda r: (r.get("bubbleReadingOrder") is None, r.get("bubbleReadingOrder") or 0))
    lines = []
    for r in others[:_PAGE_CONTEXT_REGIONS]:
        line = r["text"].strip()[:_PAGE_CONTEXT_CHARS]
        translated = (r.get("translatedText") or "").strip()[:_PAGE_CONTEXT_CHARS]
        lines.append(f"  - {line} → {translated}" if translated else f"  - {line}")
    if lines:
        context += (
            "Other text on this page, in reading order (source → current translation):\n"
            + "\n".join(lines)
            + "\nTranslate only the Text below; the lines above are context.\n"
        )
    return context or None


# Why a redo asked for "another model" produced nothing without asking anyone (32 chars max, the
# backend's failure-reason column): the action was impossible, and the primary is never quietly
# asked in its place.
NO_ALTERNATE = "no_alternate"


def redo_translation(job_data, image_info, region, request_id):
    """One region's manual translation redo, through the same ladder as the page translation.

    Refusal plan §1/§4: one resolver for batch, individual and manual redo.

    - default (neither flag): the region alone with its page context on the job's primary, then
      the §1 path on a decline (one refusal alternate with context, then bare).
    - ``bareContext``: one bare request to the primary. Its decline is final.
    - ``startAtFallback``: skip the primary; the first eligible refusal alternate with context, and
      on its decline that same alternate bare. With ``bareContext`` too: one bare request to it.
      With no eligible alternate, nothing is asked: the result says ``no_alternate``.

    With fallbacks on, a default or bare redo whose pinned key is rejected or parked takes the
    authorized cross-provider failover, as the page translation does. ``startAtFallback`` never
    crosses: the alternate it names is the one model that redo may use.

    Returns ``(state, metrics)``: the region's ladder state (None when nothing could be asked) and
    the ladder's record.
    """
    from worker.config import TL_CONFIG

    req_prefix = f"[{request_id}] "
    provider = job_data.get("tlProvider") or TL_CONFIG.provider
    primary = job_data.get("tlModel") or TL_CONFIG.llm_model or ""
    use_fallback = job_data.get("useFallbackModels", True)
    use_fallback = True if use_fallback is None else bool(use_fallback)
    bare = _truthy(job_data.get("bareContext"))
    start_at_fallback = _truthy(job_data.get("startAtFallback"))
    refusal_list = refusal_alternates(job_data)
    routing_strategy = job_data.get("routingStrategy") or "lowest-cost"
    source_lang = region.get("detectedLanguage") or job_data.get("sourceLanguage") or "ja"
    # `targetLanguage` was once ignored here, so a series targeting anything but English was
    # redone into English.
    target_lang = job_data.get("targetLanguage") or "en"
    schema = translation_schema(bool(job_data.get("refusalFields")))

    # Model sync: retired alternates are never chosen (see the ordinary chain below for the primary).
    refusal_list = without_retired(provider, refusal_list)
    first = primary
    alternates = refusal_list
    if start_at_fallback:
        target = eligible_alternate(provider, primary, refusal_list, use_fallback)
        if target is None:
            logger.info(
                f"{req_prefix}Redo asked for another model, but none is eligible "
                f"(fallbacks={'on' if use_fallback else 'off'}, alternates={len(refusal_list)}); nothing asked"
            )
            return None, None
        # The alternate is the one model this redo may use: its decline goes to its own bare
        # request, never to a second alternate.
        first, alternates = target[1], []
    # Format recovery through ordinary alternates is the automatic contextual path's; a manual
    # bare or alternate redo asks only the model it names.
    fallback_target = (
        resolve_fallback_target(provider, primary, TL_CONFIG.resolve_key(provider), use_fallback)
        if use_fallback
        else None
    )
    ordinary = [] if (bare or start_at_fallback) else ordinary_alternates(job_data, provider, first, fallback_target)
    if ordinary and use_fallback:
        # A retired model hands its place to the first live fallback. A redo that names its model
        # (bare, or on the alternate) asks that model: the owner chose it.
        chain = live_chain(provider, [first, *ordinary], stage="Translation redo", req_prefix=req_prefix)
        first, ordinary = chain[0], chain[1:]
    context_str = "" if bare else (page_context_for_region(image_info, region["id"]) or "")

    def credential_failover():
        """The authorized cross-provider failover, as the page handler has it: asked only once the
        pinned key was rejected or is parked. A redo that names its alternate does not cross."""
        target = resolve_fallback_target(provider, primary, TL_CONFIG.resolve_key(provider), use_fallback, req_prefix)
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

    def call_bare(target_region, model, outcome):
        return translate_bare(
            target_region["id"],
            target_region["text"],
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
        f"{req_prefix}Redo translation: model={provider}/{first or '-'} "
        f"context={'bare' if bare else 'full'} start_at_fallback={start_at_fallback} "
        f"fallbacks={'on' if use_fallback else 'off'} refusal_alternates={len(alternates)}"
    )
    ladder = Ladder(
        Settings(
            provider=provider,
            primary=first,
            use_fallback_models=use_fallback,
            refusal_alternates=alternates,
            ordinary=ordinary,
            credential_failover=credential_failover if use_fallback and not start_at_fallback else None,
            response_schema=schema,
            context_str=context_str,
            source_lang=source_lang,
            target_lang=target_lang,
            routing_strategy=routing_strategy,
            max_batch_size=1,
            request_id=request_id,
            concurrency=1,
            initial_mode=BARE if bare else FULL,
        ),
        [region],
        [[region]],
        call_batch=call_batch,
        call_bare=call_bare,
    )
    states = ladder.run()
    return states[region["id"]], ladder.metrics()


def process_region_redo(job_data):
    image_id = job_data["imageId"]
    region_id = job_data["regionId"]
    redo_type = job_data["redoType"]  # 'ocr' or 'translation'

    # Generate request_id specifically for translation redo tracking
    request_id = str(uuid.uuid4())[:8] if redo_type == "translation" else None
    req_prefix = f"[{request_id}] " if request_id else ""

    if redo_type == "translation":
        logger.info(f"{req_prefix}Processing region redo: {region_id} on image {image_id} with type {redo_type}")
    else:
        logger.info(f"[Region Redo] Processing region: {region_id} on image {image_id} with type {redo_type}")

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
            if redo_type == "translation":
                logger.error(f"{req_prefix}Failed to get image info: {res.status_code}")
            else:
                logger.error(f"[Region Redo] Failed to get image info: {res.status_code}")
            return
        image_info = res.json()
        image_info["storagePath"]
        ocr_regions = image_info.get("ocrRegions", [])
    except Exception as e:
        if redo_type == "translation":
            logger.error(f"{req_prefix}Error fetching image details: {e}")
        else:
            logger.error(f"[Region Redo] Error fetching image details: {e}")
        return

    region = None
    for r in ocr_regions:
        if r["id"] == region_id:
            region = r
            break

    if region is None:
        if redo_type == "translation":
            logger.error(f"{req_prefix}Region {region_id} not found in image details")
        else:
            logger.warning(f"[Region Redo] Region {region_id} not found in image details")
        return

    try:
        img_bytes = download_image(image_info)
    except Exception as e:
        if redo_type == "translation":
            logger.error(f"{req_prefix}Error downloading image: {e}")
        else:
            logger.error(f"[Region Redo] Error downloading image: {e}")
        return

    # jobId travels with the callback so the cost row it produces can be tied back to the job that
    # spent it, the way every other callback's can. The region route has only the region id to go on.
    callback_payload = {"redoType": redo_type}
    if job_data.get("jobId"):
        callback_payload["jobId"] = job_data["jobId"]

    if redo_type == "ocr":
        try:
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            img_h, img_w = img.shape[:2]

            x, y, width, height = (
                region["bboxX"],
                region["bboxY"],
                region["bboxW"],
                region["bboxH"],
            )
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_w, x + width), min(img_h, y + height)

            if (x2 - x1) > 0 and (y2 - y1) > 0:
                crop = img[y1:y2, x1:x2]
                _is_success, buffer = cv2.imencode(".jpg", crop)
                crop_bytes = buffer.tobytes()

                text, confidence = perform_redo_ocr(
                    crop_bytes, region["detectedLanguage"], "user_rejected", job_data=job_data
                )
                detected_lang = detect_language(text)
                callback_payload["text"] = text
                callback_payload["confidence"] = confidence
                callback_payload["detectedLanguage"] = detected_lang
                logger.info(
                    f"[Region Redo] Redo OCR done for {region_id} (len={len(text or '')}, conf={confidence}, "
                    f"lang={detected_lang})"
                )
        except Exception as e:
            logger.error(f"[Region Redo] Redo OCR failed: {e}")
            raise

    elif redo_type == "translation":
        try:
            state, metrics = redo_translation(job_data, image_info, region, request_id)
            # Only report text when there is text. The backend keeps the region's previous
            # translation when a redo produced nothing, and it needs `redoType` to know which
            # job this callback belongs to without inferring it from the payload's shape.
            if state is not None and state.accepted is not None:
                callback_payload["translatedText"] = state.accepted["translatedText"]
                callback_payload["translationFailed"] = False
                if state.answered_by:
                    callback_payload["modelIdentifier"] = "/".join(state.answered_by)
                callback_payload["contextMode"] = state.accepted_mode
                callback_payload["recoveryStage"] = state.accepted_stage
            else:
                callback_payload["translationFailed"] = True
                # Say which kind of nothing this was: a refusal needs a different model, an
                # unreadable source needs re-OCR, a block or a missing alternate needs a person,
                # and only "unavailable" clears by itself.
                callback_payload["failureReason"] = NO_ALTERNATE if state is None else (state.failure or "unavailable")
                # Only the model's own stated reason is quoted to the user, never our wording.
                if state is not None and state.stated_reason:
                    callback_payload["refusalDetail"] = state.stated_reason
            if metrics is not None:
                callback_payload["recovery"] = metrics
            logger.info(
                f"{req_prefix}Redo translation for {region_id}: "
                f"failed={callback_payload['translationFailed']} "
                f"reason={callback_payload.get('failureReason') or '-'}"
            )
        except Exception as e:
            logger.error(f"{req_prefix}Redo Translation failed: {e}")
            raise

    # Attach the job's spend to the callback. This lived inside the translation branch alone, so a
    # region redo that re-read the crop through a paid cloud model — exactly what perform_redo_ocr
    # does whenever the OCR provider is not local — recorded the call and then dropped it, the same
    # way redo translation did before PR #30. Both branches spend money; both report it now.
    from worker.utils.rate_limit import build_cost_payload, format_cost, get_job_costs

    cost_payload = build_cost_payload(get_job_costs())
    if cost_payload:
        callback_payload["cost"] = cost_payload
        cost_str = format_cost(cost_payload.get("estimated_cost"))
        if cost_payload["unknown_calls"]:
            cost_str += f" ({cost_payload['unknown_calls']} of {len(cost_payload['breakdown'])} calls unpriced)"
        cost_msg = (
            f"Redo {redo_type} estimated cost: {cost_str} "
            f"(Tokens: in={cost_payload['prompt_tokens']}, out={cost_payload['completion_tokens']})"
        )
        if redo_type == "translation":
            logger.info(f"{req_prefix}{cost_msg}")
        else:
            logger.info(f"[Region Redo] {cost_msg}")

    try:
        callback_url = CALLBACK_URL.replace("/jobs/callback", f"/ocr-regions/{region_id}/callback")
        res = requests.post(callback_url, json=callback_payload, headers=backend_headers(), timeout=(5, 30))
        res.raise_for_status()
        if redo_type == "translation":
            logger.info(f"{req_prefix}Callback status code: {res.status_code}")
        else:
            logger.debug(f"[Region Redo] Callback status code: {res.status_code}")
    except Exception as e:
        if redo_type == "translation":
            logger.error(f"{req_prefix}Failed to post callback: {e}")
        else:
            logger.error(f"[Region Redo] Failed to post callback: {e}")
        raise
