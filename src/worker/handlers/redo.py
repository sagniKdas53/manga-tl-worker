import uuid

import cv2
import numpy as np
import requests

from worker.config import CALLBACK_URL, backend_headers, logger
from worker.services.ocr import perform_redo_ocr
from worker.services.translation import build_context_string, translate_text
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

                text, confidence = perform_redo_ocr(crop_bytes, region["detectedLanguage"], "user_rejected")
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
            text = region["text"]
            lang = region["detectedLanguage"]
            # Two switches the Element Inspector can set per redo. "Bare" sends the region's own
            # source text and the instruction, nothing else -- no page manifest, no series
            # metadata, no sibling lines -- which is the cheapest test of whether the breadth of
            # the prompt is what a model is objecting to.
            bare_context = _truthy(job_data.get("bareContext"))
            # `useFallbackModels` was ignored here, so a region redo always ran with the fallback
            # ladder on even when the chapter had it switched off.
            use_fallback_models = job_data.get("useFallbackModels", True)
            if use_fallback_models is None:
                use_fallback_models = True
            # `targetLanguage` was ignored too, so a series targeting anything but English was
            # redone into English.
            target_lang = job_data.get("targetLanguage") or "en"
            context_str = None if bare_context else page_context_for_region(image_info, region_id)
            logger.info(
                f"{req_prefix}Redo Translation options: bare_context={bare_context} "
                f"use_fallback_models={use_fallback_models} target_lang={target_lang} "
                f"start_at_fallback={_truthy(job_data.get('startAtFallback'))}"
            )
            tl_outcome = {}
            translated = translate_text(
                text,
                source_lang=lang,
                target_lang=target_lang,
                request_id=request_id,
                use_fallback_models=bool(use_fallback_models),
                provider=job_data.get("tlProvider"),
                model=job_data.get("tlModel"),
                context_str=context_str,
                start_at_fallback=_truthy(job_data.get("startAtFallback")),
                outcome=tl_outcome,
            )
            # Only report text when there is text. The backend keeps the region's previous
            # translation when a redo produced nothing, and it needs `redoType` to know which
            # job this callback belongs to without inferring it from the payload's shape.
            if translated is not None and str(translated).strip():
                callback_payload["translatedText"] = translated
                callback_payload["translationFailed"] = False
            else:
                callback_payload["translationFailed"] = True
                # Say which kind of nothing this was. A refused redo and a timed-out redo both
                # leave the region's previous translation in place and look identical in the
                # Reader; only this tells the user whether to change the model or just try again.
                # The single-region path sends no JSON, so there is no declared reason here --
                # the classifier's verdict is all there is.
                verdict = tl_outcome.get("verdict")
                if verdict is not None and verdict.refused:
                    callback_payload["failureReason"] = "refused"
                    # Only when the model actually said something. `category` is the provider's
                    # own refusal category where one came back; our own wording must not be
                    # quoted to the user as the model's stated reason.
                    if verdict.category:
                        callback_payload["refusalDetail"] = verdict.category
                elif verdict is not None and verdict.unreadable:
                    callback_payload["failureReason"] = "unreadable"
                else:
                    callback_payload["failureReason"] = "unavailable"
            logger.info(
                f"{req_prefix}Redo translation for {region_id}: failed={translated is None} "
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
