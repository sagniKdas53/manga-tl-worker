import gc
import json
import logging

import cv2
import numpy as np

from worker.config import redact
from worker.model_manager import get_local_ocr_backend, model_manager
from worker.services.retired_models import live_chain
from worker.utils.image import downscale_for_ocr

logger = logging.getLogger(__name__)

OCR_REFUSAL_PATTERNS = [
    "i cannot",
    "i can't",
    "i'm sorry",
    "i am sorry",
    "as an ai",
    "as a language model",
    "unable to",
    "not able to",
    "cannot process",
    "cannot fulfill",
    "not capable",
]


def is_valid_ocr_text(text):
    if not text or not text.strip():
        return False
    text_lower = text.strip().lower()
    for pattern in OCR_REFUSAL_PATTERNS:
        if pattern in text_lower:
            logger.warning(f"[OCR] Rejected OCR response: matches refusal pattern '{pattern}'")
            return False
    return True


OCR_SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": ["text"],
}


def parse_paddle_ocr_results(raw_results):
    results = []
    if raw_results is None:
        return results

    try:
        if not isinstance(raw_results, list):
            raw_results = [raw_results]

        for result in raw_results:
            dt_polys = result.get("dt_polys", [])
            rec_texts = result.get("rec_texts", [])
            rec_scores = result.get("rec_scores", [])

            # Support detection-only mode
            if dt_polys and not rec_texts:
                rec_texts = [""] * len(dt_polys)
                rec_scores = [1.0] * len(dt_polys)

            count = min(len(dt_polys), len(rec_texts), len(rec_scores))
            for i in range(count):
                bbox = dt_polys[i]
                if hasattr(bbox, "tolist"):
                    bbox = bbox.tolist()
                results.append((bbox, rec_texts[i], float(rec_scores[i])))

    except Exception as e:
        logger.error(f"[OCR] Failed parsing PaddleOCR results: {e}")

    return results


def parse_rapid_ocr_results(raw_result):
    """Normalize RapidOCR output to the worker's (polygon, text, confidence) tuples.

    RapidOCR returns a TextDetOutput when recognition is disabled and a RapidOCROutput for
    full OCR. Both expose boxes and scores, while only the latter exposes text strings.
    """
    if raw_result is None:
        return []

    def field(name, default=None):
        if isinstance(raw_result, dict):
            return raw_result.get(name, default)
        return getattr(raw_result, name, default)

    boxes = field("boxes")
    if boxes is None:
        return []

    texts = field("txts")
    scores = field("scores")
    results = []

    for index, bbox in enumerate(boxes):
        if hasattr(bbox, "tolist"):
            bbox = bbox.tolist()

        try:
            text = texts[index] if texts is not None else ""
        except (IndexError, TypeError):
            text = ""

        try:
            score = scores[index] if scores is not None else 1.0
        except (IndexError, TypeError):
            score = 1.0

        results.append((bbox, text or "", float(score)))

    return results


#: The model a cloud OCR provider falls back to when neither the job nor OCR_VLM_MODEL names one.
#: Kept identical to the batched OCR handler (handlers/ocr.py), so a redo reads with what OCR read.
DEFAULT_CLOUD_OCR_MODELS = {
    "openai": "gpt-4o-mini",
    "openrouter": "google/gemini-2.5-flash",
    "gemini": "gemini-1.5-flash",
    "anthropic": "claude-3-5-sonnet-20241022",
    "nvidia": "nvidia/nemotron-nano-12b-v2-vl",
}

CLOUD_OCR_PROVIDERS = ("openai", "openrouter", "gemini", "anthropic", "nvidia")


def _redo_prompt(qa_feedback):
    feedback_instruction = ""
    if qa_feedback:
        if qa_feedback.lower() == "user_rejected":
            feedback_instruction = (
                " The user rejected the previous OCR result. Please provide a clean, accurate extraction."
            )
        else:
            feedback_instruction = f" The QA reviewer rejected the previous extraction with this feedback: '{qa_feedback}'. Please fix the issue."

    return (
        "Respond with a JSON object containing the text shown in this image "
        "and your confidence score. Use the format: "
        '{"text": "<extracted text>", "confidence": <0.0-1.0>}. '
        "If the text is a sound effect (SFX), gibberish, an author handle, or already completely in English, return an empty string for text. "
        'If there is no valid text to extract, use {"text": "", "confidence": 0.0}. '
        "Do not add any explanations or notes outside the JSON."
        f"{feedback_instruction}"
    )


def _ocr_system_prompt(lang=None):
    """The redo's system prompt: read the text, never translate it.

    Without one, a schema'd vision call falls back to the translation JSON prompt, which asks for
    English and would put a translation where the source text belongs.
    """
    from worker.services.translation import LANG_MAP

    language = f" The source language is {LANG_MAP.get(lang.lower(), lang)}." if lang else ""
    return (
        "You are an expert manga OCR system. Read the text in the provided image crop exactly as "
        f"written, in its original language; never translate it.{language} Return ONLY a valid JSON "
        "object matching the schema. If the text is a sound effect (SFX), gibberish, an author "
        "handle, or already completely in English, return an empty string for the text field."
    )


def try_cloud_ocr(img_crop_bytes, provider, api_key, model, qa_feedback=None, routing_strategy=None, lang=None):
    """Read one crop with a cloud VLM. ``(text, confidence)``, or None when nothing usable came back.

    Goes through LLMClient like every other cloud call, so a redo gets the job's routing strategy,
    provider pins, cooldowns, key parking, refusal classification and cost recording. It used to
    post to each provider itself and got none of those (worker #139).
    """
    import base64

    from worker.services.translation import try_cloud_ai_vision

    base64_image = base64.b64encode(img_crop_bytes).decode("utf-8")
    raw = try_cloud_ai_vision(
        provider,
        api_key,
        model,
        _redo_prompt(qa_feedback),
        base64_image,
        response_schema=OCR_SINGLE_SCHEMA,
        system_prompt=_ocr_system_prompt(lang),
        routing_strategy=routing_strategy,
    )
    if not raw:
        return None
    try:
        parsed = json.loads(raw.strip().removeprefix("```json").removesuffix("```").strip())
        text = parsed.get("text", "")
        confidence = float(parsed.get("confidence", 1.0))
        return text.strip(), min(max(confidence, 0.0), 1.0)
    except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
        return raw.strip(), 1.0


def redo_ocr_ladder(provider, job_model, use_fallback_models, job_data=None):
    """The models cloud OCR tries, in order: the batched OCR handler and a redo share this ladder.

    The job's OCR model (chapter or series override, else Settings), else OCR_VLM_MODEL when it is
    on the same provider, else the provider's default. Then, with fallback on, the job's
    ``ocrFallbackModels`` snapshot when it carries one (model sync: chapter, series, Settings, then
    the env seed, already resolved for this provider), else the global OCR model when it is on the
    same provider and differs. A global model on another provider is never sent: its ID means
    nothing there. Models the provider has retired are skipped while another is left.
    """
    from worker.config import OCR_CONFIG

    same_provider = OCR_CONFIG.provider == provider
    global_model = (OCR_CONFIG.vlm_model or "").strip() if same_provider else ""
    first = (job_model or global_model or DEFAULT_CLOUD_OCR_MODELS.get(provider, "")).strip()
    ladder = [first]
    job_data = job_data or {}
    if use_fallback_models:
        if "ocrFallbackModels" in job_data:
            raw = job_data.get("ocrFallbackModels")
            for model in raw if isinstance(raw, list) else []:
                model = str(model or "").strip()
                if model and model not in ladder:
                    ladder.append(model)
        elif global_model and global_model != first:
            ladder.append(global_model)
    return live_chain(provider, ladder, stage="OCR")


def perform_redo_ocr(img_crop_bytes, lang, qa_feedback=None, job_data=None):
    """Re-read one region. ``job_data`` (the redo or QA job) carries the chapter's resolved OCR
    provider, model, routing strategy and fallback toggle; without it the global OCR settings apply."""
    from worker.config import OCR_CONFIG

    job_data = job_data or {}
    provider = (job_data.get("ocrProvider") or OCR_CONFIG.provider or "").strip()
    api_key = OCR_CONFIG.resolve_key(provider)
    routing_strategy = job_data.get("routingStrategy") or "lowest-cost"
    use_fallback = job_data.get("useFallbackModels", True)
    use_fallback = True if use_fallback is None else bool(use_fallback)

    # Try Cloud AI OCR if configured
    if api_key and provider in CLOUD_OCR_PROVIDERS:
        for current_model in redo_ocr_ladder(provider, job_data.get("ocrModel"), use_fallback, job_data):
            try:
                logger.debug(
                    f"[OCR Redo] Trying Cloud AI OCR with provider '{provider}' and model '{current_model}'..."
                )
                result = try_cloud_ocr(
                    img_crop_bytes, provider, api_key, current_model, qa_feedback, routing_strategy, lang=lang
                )
                if result:
                    text, confidence = result
                    if text and is_valid_ocr_text(text):
                        logger.debug(
                            f"[OCR Redo] Cloud AI OCR Success using '{current_model}': '{text}' (conf={confidence})"
                        )
                        return text, confidence
            except Exception as e:
                logger.error(f"[OCR Redo] Cloud AI OCR with model '{current_model}' failed: {redact(e)}")

    # Try the local engine first — the lazy-init reader resolves a det/rec pair for the region's
    # language, so a Korean region redone here gets PP-OCRv5 rather than the PP-OCRv6 pair that has
    # no Hangul charset. No model id is threaded through: redo has no per-job model choice, and the
    # catalog default already picks something that can read the script. Which engine runs follows
    # the same backend selection as process_ocr — RapidOCR on Linux ARM64, PaddleOCR elsewhere.
    local_backend = get_local_ocr_backend()
    _redo_reader = None
    if not api_key or provider in ("paddleocr", "local"):
        if local_backend == "rapidocr":
            _redo_reader = model_manager.get_rapid_ocr_reader(lang)
        else:
            _redo_reader = model_manager.get_paddle_ocr_reader(lang)

    if _redo_reader is not None:
        try:
            logger.debug(f"[OCR Redo] Trying local {local_backend} OCR...")
            nparr = np.frombuffer(img_crop_bytes, np.uint8)
            img_crop = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            del nparr
            if img_crop is not None:
                img_crop, _ = downscale_for_ocr(img_crop, max_dim=1024)
                if local_backend == "rapidocr":
                    crop_results = _redo_reader(img_crop)
                    parsed_crop_results = parse_rapid_ocr_results(crop_results)
                else:
                    crop_results = _redo_reader.predict(img_crop)
                    parsed_crop_results = parse_paddle_ocr_results(crop_results)
                del img_crop
                gc.collect()
                if parsed_crop_results:
                    text = " ".join(line[1] for line in parsed_crop_results if line[1].strip())
                    if not is_valid_ocr_text(text):
                        logger.warning(f"[OCR Redo] Local OCR result rejected by validation: '{text}'")
                        text = ""
                    confidence = float(np.mean([line[2] for line in parsed_crop_results]))
                    logger.debug(f"[OCR Redo] Local {local_backend} Success: '{text}' (conf={confidence})")
                    return text.strip(), confidence
        except Exception as e:
            logger.error(f"[OCR Redo] Local {local_backend} OCR failed: {e}")

    return "", 0.0
