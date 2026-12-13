import copy
import json
import logging
import os
import re
import time
import uuid

import requests

from worker.config import (
    JUNK_REGION_MIN_CONFIDENCE,
    TYPESET_SFX,
    log_payload,
    logger,
)
from worker.services.call_outcome import DECLINED, CallOutcome
from worker.services.call_outcome import UNREADABLE as CALL_UNREADABLE
from worker.services.llm_client import (  # noqa: F401
    PROVIDER_COOLDOWNS,
    LLMClient,
    is_provider_auth_parked,
    wait_for_cooldown,
)
from worker.services.reasoning import TRANSLATION_TOKENS_PER_REGION, answer_budget
from worker.services.refusal import (  # noqa: F401  (REFUSAL_PATTERN re-exported)
    OK,
    REFUSAL_PATTERN,
    REFUSED,
    UNREADABLE,
    Verdict,
    classify_structured,
    classify_text,
    lexical_suspicion,
    record_refusal_outcome,
)
from worker.utils.rate_limit import enforce_rate_limit, estimate_cost  # noqa: F401
from worker.utils.text import clean_translated_text, contains_japanese

LANG_MAP = {
    "ja": "Japanese",
    "en": "English",
    "ko": "Korean",
    "zh-tw": "Traditional Chinese",
    "zh-cn": "Simplified Chinese",
    "zh": "Chinese",
    "auto": "Auto-Detect",
}

TRANSLATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "translation": {"type": "string"},
                    "translationNotes": {"type": "string"},
                    "emotion": {"type": "string"},
                    "tone": {"type": "string"},
                    "translationScore": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                },
                "required": ["id", "translation"],
            },
        }
    },
    "required": ["translations"],
}

# The same schema with the refusal fields, used when the `refusalFields` setting is on.
#
# Both fields are required, not optional. The setting is the lever that turns the path off, so
# there is nothing gained by leaving the model room to omit them -- and strict hosts cannot say
# "optional" anyway. Built by copy so the two schemas cannot drift: these two keys are the only
# difference. No `reason` alias here (the parser still reads one): a second required reason
# field would cost tokens on every line for nothing.
TRANSLATION_REFUSAL_JSON_SCHEMA = copy.deepcopy(TRANSLATION_JSON_SCHEMA)
_REFUSAL_ITEM = TRANSLATION_REFUSAL_JSON_SCHEMA["properties"]["translations"]["items"]
_REFUSAL_ITEM["properties"].update(
    {
        "refused": {
            "type": "boolean",
            "description": "true only if you are declining to translate this region; otherwise false.",
        },
        "refusalReason": {
            "type": "string",
            "description": 'If refused, your own short reason in plain words; otherwise "".',
        },
    }
)
_REFUSAL_ITEM["required"] = [*_REFUSAL_ITEM["required"], "refused", "refusalReason"]

# Appended to the batch system prompt when the refusal channel is on.
#
# Deliberately not an invitation. It says what the field is for, that declining is a last resort,
# and that a partial or awkward translation is preferred -- because the failure this is meant to
# fix is a decline landing in `translation` and being typeset onto the page, not a shortage of
# declines. It also forbids leaving `translation` holding the decline prose, which is the exact
# shape that made these invisible.
STRUCTURED_REFUSAL_PROMPT = """
Declining a region:
- Translate everything you can. Mature or crude content is expected in this medium; render it
  plainly rather than declining. A blunt or partial translation is far more useful than none.
- If you truly will not translate a region, set "refused": true on that region and give your own
  short "refusalReason". Leave its "translation" as an empty string.
- NEVER write a refusal, apology, placeholder or explanation into "translation". That text is
  typeset onto the page as if it were the translation.
- Refusing one region does not affect the others. Translate the rest normally."""

# Both fields are on every region, so the model has to be told what to write when it translated
# -- otherwise a required `refused` reads as a question asked about every line.
REQUIRED_REFUSAL_FIELDS_PROMPT = """- Every region carries "refused" and "refusalReason". For each region you translate, which
  should be nearly all of them, write "refused": false and "refusalReason": ""."""

MANGA_TRANSLATION_JSON_SYSTEM_PROMPT = """You are an expert manga translator.
Translate the list of manga text regions into natural English.
These regions appear in reading order. Maintain context, tone, emotion, and relationships between speakers.
Ensure consistent character names across the chapter. Maintain a consistent tone and emotion, matching the context of previous dialogue.
Inject necessary context naturally into the translation when handling ambiguous Japanese pronouns or subjects.

Region type handling:
- "speech": Translate as natural dialogue.
- "narration": Translate as third-person narrative prose.
- "sfx": Give the English sound word only, no romaji and no parentheses. GOOD: "WHAM". BAD: "DOKAA (WHAM)".
- "caption": Translate as editorial/scene-setting text.
- "sign": Translate literally, noting it's environmental text.

If multiple regions share the same conversationGroup, treat them as a continuous dialogue exchange and ensure coherent flow.

NEVER include romanized text, pinyin, romaji, or pronunciation guides. Return ONLY the target-language translation.
BAD: "Yào chūfā le o (About to depart!)"
GOOD: "About to depart!"
BAD: "ERUFU (ELF!)"
GOOD: "ELF!"

Return ONLY valid JSON format conforming to the requested schema. No conversational prefix, suffix, or markdown formatting."""

MANGA_TRANSLATION_SYSTEM_PROMPT = """You are an expert manga translator.

Translate Japanese manga dialogue into natural English.

Rules:
- Keep names unchanged and ensure consistent character names across the chapter.
- Preserve tone and emotion, matching the context of previous dialogue.
- Inject necessary context naturally into the translation when handling ambiguous Japanese pronouns or subjects.
- Do not explain.
- Do not add notes.
- Do not add quotation marks.
- NEVER include romanized text, pinyin, romaji, or pronunciation guides.
- Return only the translated text.

BAD: "Yào chūfā le o (About to depart!)"
GOOD: "About to depart!"
BAD: "ERUFU (ELF!)"
GOOD: "ELF!"
"""

PROMPT_VERSION = "batch-v3"


def is_refusal(translated):
    """True when the text is the model talking about the request instead of translating it.

    Kept as a boolean for its callers; the decision now comes from
    :mod:`worker.services.refusal`, which also separates a refusal from the model honestly
    reporting it could not read the source. Both are invalid as translations, so both are
    False here -- what differs is the routing, which the caller gets from
    :func:`classify_translation` instead.
    """
    return not classify_text(translated).usable


def classify_translation(translated):
    """The full verdict for one translation: ``OK`` / ``REFUSED`` / ``UNREADABLE``."""
    return classify_text(translated)


# Below this many words a low unique-word ratio is a loop only when the source does not repeat.
MIN_WORDS_FOR_REPETITION_CHECK = 30

_REPEATED_SOURCE = re.compile(r"(.{1,10}?)\1+[\s!！?？…。、.~〜ーっッ-]*", re.DOTALL)


def _source_repeats(source):
    """True when the source itself is repetition ("はははは", "ドドドド", "いやいやいや").

    Its translation may then repeat too ("Ha ha ha ha!"), and that is the line, not a loop.
    """
    if not source:
        return False
    return bool(_REPEATED_SOURCE.fullmatch(source)) or len(set(source)) / len(source) <= 0.5


def is_valid_translation(source, translated, request_id=None):
    req_prefix = f"[{request_id}] " if request_id else ""
    if not translated:
        logger.warning(f"{req_prefix}Validation failed reason=empty_translation source_len={len(source or '')}")
        return False

    translated_stripped = translated.strip()
    source_stripped = source.strip()

    if is_refusal(translated_stripped):
        logger.warning(
            f"{req_prefix}Validation failed reason=refusal source_len={len(source_stripped)} translation_len={len(translated_stripped)}"
        )
        return False

    # Check forbidden phrases / boilerplate
    forbidden_substrings = ["translate the following text", "text:", "output:", "json"]
    for pattern in forbidden_substrings:
        if pattern in translated_stripped.lower():
            logger.warning(
                f"{req_prefix}Validation failed "
                f"reason=contains_boilerplate "
                f"boilerplate='{pattern}' "
                f"source_len={len(source_stripped)} "
                f"translation_len={len(translated_stripped)}"
            )
            return False

    # Check if translated == source for Japanese
    if contains_japanese(source_stripped) and translated_stripped == source_stripped:
        logger.warning(f"{req_prefix}Validation failed reason=identical_to_source source_len={len(source_stripped)}")
        return False

    # Check if translated is pathologically longer than source
    if len(source_stripped) <= 5 and len(translated_stripped) > len(source_stripped) * 20:
        logger.warning(
            f"{req_prefix}Validation failed reason=pathologically_long source_len={len(source_stripped)} translation_len={len(translated_stripped)}"
        )
        return False

    # 1. CJK leak detection — Japanese/Chinese in "English" translation
    if contains_japanese(source_stripped):
        import re

        cjk_chars = re.findall(r"[\u3040-\u9FFF\uF900-\uFAFF]", translated_stripped)
        cjk_ratio = len(cjk_chars) / max(len(translated_stripped), 1)
        if cjk_ratio > 0.15:
            logger.warning(
                f"{req_prefix}Validation failed "
                f"reason=cjk_leak "
                f"cjk_ratio={cjk_ratio:.2f} "
                f"source_len={len(source_stripped)} "
                f"translation_len={len(translated_stripped)}"
            )
            return False

    # 2. Length ratio check — flag translations that are excessively long
    if len(source_stripped) > 5:
        ratio = len(translated_stripped) / len(source_stripped)
        if ratio > 10.0:
            logger.warning(
                f"{req_prefix}Validation failed "
                f"reason=length_ratio_exceeded "
                f"ratio={ratio:.1f} "
                f"source_len={len(source_stripped)} "
                f"translation_len={len(translated_stripped)}"
            )
            return False

    # 3. Duplicate word detection — filter out repetition anomalies. Only on a long answer:
    # "Ha ha ha ha!" and "No, no, no, no" are lines, not anomalies, and a low unique-word ratio
    # on a short line is how laughter and SFX read. A long degenerate loop is caught before
    # parsing by call_outcome.looks_degenerate.
    words = translated_stripped.split()
    if len(words) >= MIN_WORDS_FOR_REPETITION_CHECK or (len(words) >= 4 and not _source_repeats(source_stripped)):
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.3:
            logger.warning(
                f"{req_prefix}Validation failed "
                f"reason=excessive_repetition "
                f"unique_ratio={unique_ratio:.2f} "
                f"source_len={len(source_stripped)} "
                f"translation_len={len(translated_stripped)}"
            )
            return False

    return True


def should_typeset_region(region):
    """Should this region get English drawn onto the page at all? (R3, docs/issues.md)

    Distinct from :func:`should_translate_region`, which decides whether to *spend a model call*.
    A region that fails that one keeps its source text and is still drawn; a region that fails this
    one is left as the artist drew it, which for a sound effect is what every reference output
    does and what our own pages should have been doing all along.

    Two cases:

    - **Sound effects.** The references leave お ぇぇ さし and サシィ untouched. We set English over
      them, which means painting a slab on the artwork to do it.
    - **Unenclosed text the recogniser could not read.** Both halves matter. Lettering outside a
      balloon read confidently is real dialogue -- sample10's yellow blanket -- and a poor score
      inside a balloon is still a line somebody said. Together they are the signature of a
      stylised sound effect the recogniser guessed at, and a guess is what the translator then
      turns into a fluent sentence: sample10's misread `cu3gichi` became "Deadline countdown activated!", which
      appears nowhere in the manga and which we painted onto a desk.
    """
    region_type = region.get("regionType") or region.get("region_type")
    if region_type == "sfx" and not TYPESET_SFX:
        logger.debug(f"[Typeset Filter] Leaving sfx region as drawn: '{region.get('text', '')}'")
        return False

    confidence = region.get("confidence")
    if confidence is None:
        confidence = 1.0
    bubble_id = region.get("bubbleId") or region.get("bubble_id") or ""
    enclosed = bool(bubble_id) and not str(bubble_id).startswith("direct_text")
    if not enclosed:
        # A direct region has no verified speech container, so only source-script dialogue can
        # justify painting a new plate over artwork. OCR digits, Latin fragments, and mixed-script
        # guesses such as sample47's `三GG` are visual marks, not English dialogue to typeset.
        source_script = re.fullmatch(
            # With the marks that end ordinary lines (ねえ～, はぁ…♡), and the `.` and `~` OCR
            # often reads for … and ～.
            r"[\s\u3040-\u30FF\u3400-\u9FFF\uF900-\uFAFF\uAC00-\uD7AF\uFF66-\uFF9F"
            r"々〆ヶー―～〜~♡♥♪.！？?!…。、・「」『』（）]+",
            str(region.get("text", "")),
        )
        if not source_script:
            logger.debug(
                f"[Typeset Filter] Leaving unenclosed non-source-script region as drawn: '{region.get('text', '')}'"
            )
            return False
    if not enclosed and confidence < JUNK_REGION_MIN_CONFIDENCE:
        logger.debug(
            f"[Typeset Filter] Leaving unenclosed low-confidence region as drawn "
            f"({confidence:.2f} < {JUNK_REGION_MIN_CONFIDENCE}): '{region.get('text', '')}'"
        )
        return False

    return True


def should_translate_region(region):
    text = region.get("text", "")
    stripped = text.strip()
    confidence = region.get("confidence")
    if confidence is None:
        confidence = 1.0
    width = region.get("width") or region.get("bboxW") or 0
    height = region.get("height") or region.get("bboxH") or 0
    region_type = region.get("regionType") or region.get("region_type") or "speech"

    # SFX regions identified by layout analysis are always kept — even if small
    if region_type == "sfx":
        return True

    # Reject regions smaller than 10x10
    if width < 10 or height < 10:
        logger.debug(f"[Quality Filter] Rejecting region: too small ({width}x{height}) - text: '{text}'")
        return False

    # Special handling for SFX and Japanese kana-only text
    sfx_whitelist = {"ドン", "ガッ", "ぱんッ", "ズキュン"}

    # Check if text is in whitelist
    if stripped in sfx_whitelist:
        return True

    # Check if text is Japanese kana-only
    cleaned_for_kana = re.sub(r"[\s！？\?!\.\,\-\_\"]", "", stripped)
    is_kana_only = False
    if cleaned_for_kana:
        is_kana_only = bool(re.match(r"^[\u3040-\u309F\u30A0-\u30FF\u30FC\uFF66-\uFF9F]+$", cleaned_for_kana))

    if is_kana_only:
        return True

    # Reject low confidence regions (< 0.30)
    if confidence < 0.30:
        logger.debug(f"[Quality Filter] Rejecting region: low confidence ({confidence:.2f}) - text: '{text}'")
        return False

    # Otherwise, reject obvious garbage / non-Japanese low quality texts
    if len(stripped) < 2:
        logger.debug(f"[Quality Filter] Rejecting region: too short (len={len(stripped)}) - text: '{text}'")
        return False

    # Reject alphanumeric-only when confidence is low
    if re.match(r"^[A-Za-z0-9._-]+$", stripped) and confidence < 0.50:
        logger.debug(
            f"[Quality Filter] Rejecting region: alphanumeric-only with low confidence ({confidence:.2f}) - text: '{text}'"
        )
        return False

    return True


def _score_or_default(value, default=1.0):
    """A reported translation score, or the default when none was reported.

    0.0 is a real score and must survive: a falsy-check here read it as "absent" and replaced the
    model's lowest confidence with the highest.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def asks_for_refusals(response_schema):
    """Whether a batch schema carries the refusal fields. The prompt follows the schema, so the
    two can never disagree: a schema that requires `refused` always comes with the instructions
    for it, and one that does not never mentions it."""
    try:
        return "refused" in response_schema["properties"]["translations"]["items"]["properties"]
    except (KeyError, TypeError):
        return False


def translation_schema(refusal_fields=False):
    """The batch schema for a job. `refusal_fields` is the job's own `refusalFields` setting, read
    when it was queued, so one place decides and the two batch call sites cannot disagree."""
    return TRANSLATION_REFUSAL_JSON_SCHEMA if refusal_fields else TRANSLATION_JSON_SCHEMA


def json_system_prompt(response_schema=None):
    """The batch system prompt for this schema, with the refusal instructions when it asks for them."""
    if asks_for_refusals(response_schema):
        return (
            MANGA_TRANSLATION_JSON_SYSTEM_PROMPT
            + "\n"
            + STRUCTURED_REFUSAL_PROMPT
            + "\n"
            + REQUIRED_REFUSAL_FIELDS_PROMPT
        )
    return MANGA_TRANSLATION_JSON_SYSTEM_PROMPT


def validate_translation_response(parsed_json):
    items = []
    if isinstance(parsed_json, dict):
        if "translations" in parsed_json:
            items = parsed_json["translations"]
        elif "items" in parsed_json:
            items = parsed_json["items"]
        else:
            if all(isinstance(k, str) and isinstance(v, str) for k, v in parsed_json.items()):
                return {
                    k: {
                        "translatedText": v,
                        "translationNotes": "",
                        "emotion": "",
                        "tone": "",
                    }
                    for k, v in parsed_json.items()
                }
    elif isinstance(parsed_json, list):
        items = parsed_json

    if not isinstance(items, list):
        return None

    validated = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        rid = item.get("id")
        translation = item.get("translation")
        if not rid or not isinstance(rid, str):
            continue
        # A declared refusal, when the refusalFields setting is on. It has to survive two things this
        # function used to do to it.
        #
        # First, the dict below is built fresh from named keys, so anything not named here is
        # dropped -- `refused` and `refusalReason` would never have reached the handler.
        #
        # Second, and worse: a refusing item carries `translation: ""`, which failed the
        # `translation.strip()` gate and was skipped entirely. The region then had no entry at
        # all, the handler read None for it, and `note_failure` filed it as "unavailable" -- the
        # one reason that re-queues the whole job through RQ. A model declining one region would
        # have bought three more attempts at the entire page.
        refused = item.get("refused")
        refused = refused if isinstance(refused, bool) else str(refused).strip().lower() == "true"
        # `refusalReason` is what the schema asks for; a bare `reason` is accepted too, because
        # it is the obvious thing for a model to write and costs nothing to read.
        reason = item.get("refusalReason")
        if not isinstance(reason, str) or not reason.strip():
            reason = item.get("reason")
        reason = reason.strip() if isinstance(reason, str) else ""
        text = translation.strip() if isinstance(translation, str) else ""
        if not text and not refused:
            continue
        validated[rid] = {
            "translatedText": text or None,
            # Strict hosts get these keys as nullable rather than optional, so null means absent.
            "translationNotes": item.get("translationNotes") or "",
            "emotion": item.get("emotion") or "",
            "tone": item.get("tone") or "",
            # `or 1.0` here turned a reported score of 0.0 -- the *lowest* confidence a model can
            # give -- into 1.0, the highest. Only a missing or non-numeric score may default.
            "translationScore": _score_or_default(item.get("translationScore")),
            "refused": refused,
            "refusalReason": reason,
        }

    return validated if validated else None


def parse_and_validate_batch(response_text, unmatched_regions):
    if not response_text:
        return None

    if isinstance(response_text, dict):
        validated = validate_translation_response(response_text)
        if validated:
            return validated
        return None

    cleaned_text = response_text.strip()
    if cleaned_text.startswith("```"):
        lines = cleaned_text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned_text = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned_text)
        validated = validate_translation_response(parsed)
        if validated:
            return validated
    except Exception as e:
        # The reply itself stays out of ordinary logs: it is generated page text.
        logger.error(
            f"[Translation] Failed to parse batch translation JSON response: {type(e).__name__} "
            f"(reply_len={len(cleaned_text)})"
        )
        logger.debug(f"[Translation] Unparsed batch reply: {log_payload(response_text)}")

    return None


def _get_api_url_and_headers(provider, api_key, model):
    client = LLMClient(provider, api_key, model)
    return client.url, client.headers, client.model


def resolve_fallback_target(provider, user_model, api_key, use_fallback_models, req_prefix=""):
    """Pick the (provider, key, model) to retry with after the pinned one failed, or None.

    Normally the fallback stays on the pinned provider and only swaps the model: a chapter
    pinned to a provider presumably wants that provider, so crossing the boundary would
    quietly ignore the pin.

    The exception is AUDIT-W11. When the pinned provider's key has been rejected it is parked
    in PROVIDER_AUTH_FAILURES and short-circuits every subsequent call, so refusing to cross
    means the chapter fails 100% of its translations rather than degrading to a provider that
    works. On the 2026-08-02 run one invalid `neurometric` key did exactly that: 401 x 323, and
    every traceback carried "No fallback applied (global provider different or model identical)".
    A parked provider is not a preference worth honouring, so crossing is allowed then.
    """
    from worker import config
    from worker.config import TL_CONFIG

    if not use_fallback_models:
        return None

    global_model = TL_CONFIG.llm_model
    global_provider = TL_CONFIG.provider
    if not global_model or not global_provider:
        return None

    if global_provider == provider:
        # Same provider: only a different model is worth retrying. A job already on the global
        # model falls back to TL_FALLBACK_MODEL, if one is set.
        if global_model == user_model:
            second = config.TL_FALLBACK_MODEL
            return (provider, api_key, second) if second and second != user_model else None
        return provider, api_key, global_model

    # A pinned model's rejected BYOK key parks only its pin, so ask about this model's route.
    if not is_provider_auth_parked(provider, user_model):
        logger.info(
            f"{req_prefix}No cross-provider fallback: '{provider}' is pinned and still answering; "
            f"not substituting global default '{global_provider}'."
        )
        return None

    global_key = TL_CONFIG.resolve_key(global_provider)
    if not global_key:
        logger.error(
            f"{req_prefix}Provider '{provider}' is parked on an auth failure and the global "
            f"default '{global_provider}' has no usable key — no fallback available."
        )
        return None

    logger.warning(
        f"{req_prefix}Provider '{provider}' is parked on an auth failure (rejected key). "
        f"Crossing to global default '{global_provider}' with model '{global_model}' so the "
        f"chapter does not fail entirely — fix the '{provider}' key to restore the pin."
    )
    return global_provider, global_key, global_model


def try_cloud_ai(
    provider,
    api_key,
    model,
    prompt,
    response_schema=None,
    request_id=None,
    routing_strategy=None,
    outcome=None,
):
    """Cloud LLM text completion. Returns the content, or None when there is no usable answer.

    A refusal counts as "no usable answer" and returns None. It used to return the refusal prose,
    which is truthy -- so every caller that walks a ladder by testing the result stopped on the
    one rung guaranteed not to work, and the retry pass re-asked the model that had just declined.

    Pass a dict as ``outcome`` to learn which kind of nothing this was: it gets a ``"verdict"``
    key whose :class:`~worker.services.refusal.Verdict` distinguishes a refusal from a transient
    provider failure. Without it the caller simply sees None and retries, which is the old
    behaviour and the right one for a timeout.
    """
    client = LLMClient(
        provider=provider,
        api_key=api_key,
        model=model,
        request_id=request_id or "",
        routing_strategy=routing_strategy,
    )
    system_prompt = json_system_prompt(response_schema) if response_schema else None
    messages = [{"role": "user", "content": prompt}]
    call = client.call(messages, system_prompt=system_prompt, response_schema=response_schema)
    return _content_of(call, outcome, stage="try_cloud_ai")


def _content_of(call: CallOutcome, outcome: dict | None = None, *, stage: str) -> str | None:
    """The usable text of a classified call, or None. Shared by every cloud adapter.

    Only a ``produced`` call yields text. A truncated, context-exhausted, error-finished, empty or
    degenerate reply yields nothing *before* any caller parses or heals it -- OpenRouter's
    response-healing closes a truncated object so json.loads() succeeds, and the partial result
    used to be applied. ``outcome`` (a dict) receives the :class:`CallOutcome` as ``"call"``, and
    for a decline or an unreadable report a ``"verdict"`` as well, which is what the ladder above
    branches on.
    """
    if outcome is not None:
        outcome["call"] = call
    if call.produced:
        return call.content
    verdict = None
    if call.kind == DECLINED:
        verdict = Verdict(REFUSED, call.cause or "declined", call.category)
    elif call.kind == CALL_UNREADABLE:
        verdict = Verdict(UNREADABLE, call.cause or "unreadable")
    if verdict is not None:
        if outcome is not None:
            outcome["verdict"] = verdict
        record_refusal_outcome(call.provider, call.model, verdict, stage=stage)
    return None


def try_cloud_ai_vision(
    provider,
    api_key,
    model,
    prompt,
    base64_image,
    response_schema=None,
    system_prompt=None,
    request_id=None,
    routing_strategy=None,
    outcome=None,
):
    """Cloud VLM single-image completion. ``outcome`` works as in :func:`try_cloud_ai`."""
    client = LLMClient(
        provider=provider,
        api_key=api_key,
        model=model,
        request_id=request_id or "",
        routing_strategy=routing_strategy,
    )

    if client.is_anthropic:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64_image,
                        },
                    },
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                ],
            }
        ]

    sys_prompt = system_prompt or (json_system_prompt(response_schema) if response_schema else None)
    call = client.call(messages, system_prompt=sys_prompt, response_schema=response_schema)
    return _content_of(call, outcome, stage="try_cloud_ai_vision")


def try_cloud_ai_vision_batch(
    provider,
    api_key,
    model,
    crops,
    response_schema,
    system_prompt=None,
    request_id=None,
    routing_strategy=None,
):
    """Cloud VLM multi-image batch completion."""
    client = LLMClient(
        provider=provider,
        api_key=api_key,
        model=model,
        request_id=request_id or "",
        routing_strategy=routing_strategy,
    )

    ocr_prompt = (
        "You are an expert manga OCR system. Perform OCR on each of the provided image crops. "
        "Each crop is labeled with a Region ID header (e.g., 'Region ID: crop_0'). "
        "Extract the text and map it back to the ID exactly as specified in the JSON schema."
    )

    if client.is_anthropic:
        content_parts: list[dict] = [{"type": "text", "text": ocr_prompt}]
        for crop in crops:
            content_parts.append({"type": "text", "text": f"Region ID: {crop['id']}"})
            content_parts.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": crop["base64"],
                    },
                }
            )
        messages = [{"role": "user", "content": content_parts}]
    else:
        content_parts: list[dict] = [{"type": "text", "text": ocr_prompt}]
        for crop in crops:
            content_parts.append({"type": "text", "text": f"Region ID: {crop['id']}"})
            content_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{crop['base64']}"}}
            )
        messages = [{"role": "user", "content": content_parts}]

    sys = system_prompt or (
        "Respond with a valid JSON object matching the requested schema." if response_schema else None
    )
    call = client.call(messages, system_prompt=sys, response_schema=response_schema)
    return _content_of(call, stage="try_cloud_ai_vision_batch")


def try_local_ai(prompt, text, response_schema=None, request_id=None, model=None):
    """Run `text` through the local LLM tier.

    `prompt` is the caller's own instruction block and becomes the system message. It used to be
    accepted and silently dropped in favour of the hardcoded translation prompts below, which was
    invisible for translation callers -- they pass a translation prompt anyway -- but broke QA
    outright: `handlers/qa.py` asks for a `{"results": [...]}` object, the model was instead told to
    translate and answered `{"translations": [...]}`, and `parsed.get("results")` yielded `[]`. QA
    then reported success having produced nothing, with no error and no log line.

    The hardcoded prompts remain the default for any caller that passes nothing. ``model`` names
    the local model to ask; without it the deployment's ``LOCAL_LLM_MODEL``.
    """
    req_prefix = f"[{request_id}] " if request_id else ""
    enforce_rate_limit()

    # These defaults must match try_local_vlm_vision, docker-compose.yml and .env.example. They
    # used to disagree four ways -- this path alone said lmstudio/gemma3:4b -- so it took the
    # opposite endpoint and format branch from the deployed configuration, which is why the
    # response_format bug below went unnoticed in the one place anyone would have looked.
    local_provider = os.environ.get("LOCAL_LLM_PROVIDER", os.environ.get("LLM_PROVIDER", "ollama")).lower().strip()
    local_endpoint = os.environ.get("LOCAL_LLM_ENDPOINT", os.environ.get("LLM_ENDPOINT", "")).strip()
    model = (model or "").strip() or os.environ.get("LOCAL_LLM_MODEL", "gemma4:e4b")

    if not local_endpoint:
        if local_provider == "ollama":
            local_endpoint = "http://ollama:11434/v1/chat/completions"
        else:
            local_endpoint = "http://host.docker.internal:1234/v1/chat/completions"
    else:
        if not local_endpoint.endswith("/v1/chat/completions") and not local_endpoint.endswith("/api/v1/chat"):
            if local_endpoint.endswith("/"):
                local_endpoint += "v1/chat/completions"
            else:
                local_endpoint += "/v1/chat/completions"

    endpoints_to_try = [local_endpoint]
    if "localhost" in local_endpoint:
        endpoints_to_try.append(local_endpoint.replace("localhost", "host.docker.internal"))
    elif "host.docker.internal" in local_endpoint:
        endpoints_to_try.append(local_endpoint.replace("host.docker.internal", "localhost"))

    default_system_pr = json_system_prompt(response_schema) if response_schema else MANGA_TRANSLATION_SYSTEM_PROMPT
    system_pr = prompt or default_system_pr

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_pr},
            {"role": "user", "content": text},
        ],
    }

    if response_schema:
        # `format: "json"` is Ollama's *native* /api/chat field; the endpoint above is its
        # OpenAI-compatible /v1/chat/completions shim, which ignores the unknown key. Verified
        # against a live instance: response_format returns an object, format returns prose.
        payload["response_format"] = {"type": "json_object"}

    response = None
    for endpoint in endpoints_to_try:
        try:
            logger.info(f"{req_prefix}Trying Local AI endpoint '{endpoint}' using model '{model}'...")

            from worker.utils.lock import acquire_lock

            with acquire_lock("local-llm"):
                start = time.perf_counter()
                response = requests.post(endpoint, json=payload, timeout=300)
                response.raise_for_status()
                data = response.json()
                elapsed = time.perf_counter() - start

            logger.info(f"{req_prefix}Provider={local_provider} Model={model} Time={elapsed:.2f}s")
            return data.get("choices", [{}])[0].get("message", {}).get("content", "")
        except Exception as e:
            logger.error(f"{req_prefix}Local AI connection failed for '{endpoint}': {e}")
            if "response" in locals() and response is not None and hasattr(response, "text"):
                logger.debug(f"{req_prefix}Local AI response body: {response.text}")

    return None


def try_deepl(text, target_lang="en", request_id=None):
    req_prefix = f"[{request_id}] " if request_id else ""
    deepl_key = os.environ.get("DEEPL_API_KEY", os.environ.get("DEEPL_KEY", "")).strip()
    if not deepl_key:
        return None

    if deepl_key.endswith(":fx"):
        url = "https://api-free.deepl.com/v2/translate"
    else:
        url = "https://api.deepl.com/v2/translate"

    try:
        logger.info(f"{req_prefix}Sending request to DeepL API...")
        headers = {
            "Authorization": f"DeepL-Auth-Key {deepl_key}",
            "Content-Type": "application/json",
        }
        payload = {"text": [text], "target_lang": target_lang.upper()}
        if logger.isEnabledFor(logging.TRACE):  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] DeepL Request URL: {url}")  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] DeepL Request Headers: {headers}")  # type: ignore

        start = time.perf_counter()
        res = requests.post(url, json=payload, headers=headers, timeout=8)
        elapsed = time.perf_counter() - start
        logger.info(f"{req_prefix}Provider=deepl Model=deepl Time={elapsed:.2f}s")
        if logger.isEnabledFor(logging.TRACE):  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] DeepL Response Status: {res.status_code}")  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] DeepL Response Headers: {dict(res.headers)}")  # type: ignore

        if res.status_code == 200:
            res_json = res.json()
            translated = res_json["translations"][0]["text"]
            logger.info(f"{req_prefix}DeepL translation succeeded (len={len(translated)})")
            return translated
        else:
            logger.error(f"{req_prefix}DeepL API returned error: {res.status_code}")
    except Exception as e:
        logger.error(f"{req_prefix}DeepL Translation failed: {e}")
    return None


def try_google_translate(text, source_lang="auto", target_lang="en", request_id=None):
    req_prefix = f"[{request_id}] " if request_id else ""
    try:
        logger.info(f"{req_prefix}Falling back to free Google Translate API...")
        import urllib.parse

        url = (
            f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={source_lang}&tl={target_lang}&dt=t&q="
            + urllib.parse.quote(text)
        )

        start = time.perf_counter()
        res = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        elapsed = time.perf_counter() - start
        if logger.isEnabledFor(logging.TRACE):  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] Google Translate Request URL: {url}")  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] Google Translate Response Status: {res.status_code}")  # type: ignore
            logger.trace(f"{req_prefix}[TRACE] Google Translate Response Headers: {dict(res.headers)}")  # type: ignore
        logger.info(f"{req_prefix}Provider=google_translate Model=free_api Time={elapsed:.2f}s")

        if res.status_code == 200:
            data = res.json()
            translated = "".join([part[0] for part in data[0] if part[0]])
            logger.info(f"{req_prefix}Google Translate succeeded (len={len(translated)})")
            return translated
    except Exception as e:
        logger.error(f"{req_prefix}Google Translate fallback failed: {e}")
    return None


def translate_text(
    text,
    source_lang="auto",
    target_lang="en",
    request_id=None,
    use_fallback_models=True,
    provider=None,
    model=None,
    context_str=None,
    start_at_fallback=False,
    outcome=None,
):
    """Translate one piece of text, walking the rungs until one answers.

    ``outcome`` is an optional dict the caller passes in to be told *why* nothing came back. On a
    refusal it gets ``{"verdict": Verdict}``. The single-region path has no JSON and so no
    declared ``refusalReason``, so a region redo has nothing else to report -- without this the
    Reader could only say the redo produced nothing, which is the ambiguity this whole change is
    about.

    ``start_at_fallback`` skips the pinned model and starts one rung down, on the same provider.
    It exists for the Element Inspector's "on the fallback model" redo: when the pinned model has
    already refused a region, asking it again is the one thing guaranteed not to help.
    """
    if not request_id:
        request_id = str(uuid.uuid4())[:8]
    req_prefix = f"[{request_id}] "

    from worker.config import TL_CONFIG

    provider = provider or TL_CONFIG.provider
    api_key = TL_CONFIG.resolve_key(provider)
    user_model = model or TL_CONFIG.llm_model

    # LOCAL_ONLY mode: when provider is a local runtime, skip all cloud tiers
    local_only = provider in ("ollama", "lmstudio")

    tgt_name = LANG_MAP.get(target_lang.lower(), target_lang)
    ctx_prefix = f"Context: {context_str}\n\n" if context_str else ""
    prompt = f"Translate the following text to natural {tgt_name}, maintaining its tone and context. Respond ONLY with the translated text. Do not include any tags, notes, or explanations. NEVER include romanized text, pinyin, romaji, or pronunciation guides. (e.g. BAD: 'ERUFU (ELF!)', GOOD: 'ELF!').\n\n{ctx_prefix}Text: {text}"

    # What will actually be asked, nothing more. The banner this replaces listed rungs this function
    # never calls (local LLM, DeepL, Google) and hardcoded models that were not the job's ("Llama
    # :free", "Claude 3.5 Sonnet"), which is how a log default came to be read as a billed call.
    logger.info(
        f"{req_prefix}Single-region translation: provider={provider} model={user_model or '-'} "
        f"context={'yes' if context_str else 'no'} start_at_fallback={start_at_fallback} "
        f"fallback={'on' if use_fallback_models else 'off'}"
    )

    if local_only:
        translated = try_local_ai(prompt, text, request_id=request_id)
        if translated:
            cleaned = clean_translated_text(translated)
            if is_valid_translation(text, cleaned, request_id=request_id):
                return cleaned
    else:
        # 1. Cloud LLM Layer
        if api_key:
            # AUDIT-Q3: a third phantom cache key lived here — the entry names only handlers/qa.py.
            # Same shape, no TL cache behind it, and this one fired once per text segment rather
            # than once per image, so it was the noisiest of the three.
            if start_at_fallback:
                logger.info(
                    f"{req_prefix}Skipping pinned model '{user_model}' (start_at_fallback): "
                    "asking the model that already refused would only refuse again."
                )
            else:
                logger.info(f"{req_prefix}Trying provider '{provider}' with model '{user_model}'...")
                # try_cloud_ai returns None for a refusal as well as a failure, having already
                # logged and counted which it was, so this falls through to the next rung either
                # way instead of re-asking the model that declined.
                translated = try_cloud_ai(provider, api_key, user_model, prompt, request_id=request_id, outcome=outcome)
                if translated:
                    cleaned = clean_translated_text(translated)
                    if is_valid_translation(text, cleaned, request_id=request_id):
                        return cleaned

            # Fallback to the global default, crossing providers only if the pinned one is parked.
            fallback = resolve_fallback_target(provider, user_model, api_key, use_fallback_models, req_prefix)
            if fallback:
                fb_provider, fb_key, fb_model = fallback
                logger.info(f"{req_prefix}Falling back to '{fb_provider}' with model '{fb_model}'...")
                translated = try_cloud_ai(fb_provider, fb_key, fb_model, prompt, request_id=request_id, outcome=outcome)
                if translated:
                    cleaned = clean_translated_text(translated)
                    if is_valid_translation(text, cleaned, request_id=request_id):
                        return cleaned
                else:
                    logger.error(f"{req_prefix}Translation with fallback '{fb_provider}'/'{fb_model}' failed.")
            else:
                logger.info(f"{req_prefix}No fallback applied (model identical, or fallback disabled).")

    logger.error(f"{req_prefix}All translation tiers failed (source_len={len(text or '')})")
    return None


def build_batch_prompt(regions, context_str="", source_lang="ja", target_lang="en"):
    """The contextual batch prompt: ``context_str`` (manifest, series and page context), then the
    regions to answer for as ``Input``. Only the regions in ``Input`` are output targets; anything
    the context repeats is there to be read, not translated."""
    bubbles_input = []
    for r in regions:
        entry = {
            "id": r["id"],
            "panel": r.get("panelReadingOrder") or r.get("panelId") or 0,
            "bubble": r.get("bubbleReadingOrder") or 0,
            "speaker": r.get("speakerLabel") or None,
            "regionType": r.get("regionType") or "speech",
            "conversationGroup": r.get("conversationId") or None,
            "text": r["text"],
        }
        if r.get("qaStatus") == "failed" and r.get("qaFeedback"):
            entry["previousTranslation"] = r.get("translatedText")
            entry["qaFeedback"] = r.get("qaFeedback")
        bubbles_input.append(entry)
    bubbles_json = json.dumps(bubbles_input, ensure_ascii=False, indent=2)
    src_name = LANG_MAP.get(source_lang.lower(), source_lang)
    tgt_name = LANG_MAP.get(target_lang.lower(), target_lang)
    prompt = f"""{context_str}These text regions appear in reading order.
Each region has a "regionType" field indicating its category (speech/narration/sfx/caption/sign).
Regions with the same "conversationGroup" are part of the same dialogue exchange.
Translate each region from {src_name} to natural {tgt_name} according to its type and maintain conversational coherence within groups.

Preserve:
- tone
- emotional state
- relationships
- ongoing conversation

Region type handling:
- "speech": Translate as natural dialogue.
- "narration": Translate as third-person narrative prose.
- "sfx": Give the {tgt_name} sound word only, no romanization and no parentheses. GOOD: "WHAM". BAD: "DOKAA (WHAM)".
- "caption": Translate as editorial/scene-setting text.
- "sign": Translate literally, noting it's environmental text.

If multiple regions share the same conversationGroup, treat them as a continuous dialogue exchange and ensure coherent flow.

NEVER include romanized text, pinyin, romaji, or pronunciation guides. Return ONLY the target-language translation.
BAD: "Yào chūfā le o (About to depart!)"
GOOD: "About to depart!"
BAD: "ERUFU (ELF!)"
GOOD: "ELF!"

If a region has "previousTranslation" and "qaFeedback" fields, it means the previous translation attempt failed QA (e.g. text overflow, poor phrasing, or formatting issues). Adjust your translation accordingly based on the feedback (for example, shortening the text to fit if it overflowed).

You MUST return a JSON object containing a "translations" key with an array of objects.
Each object in the array MUST have the following keys:
- "id" (the original string ID)
- "translation" (your {tgt_name} translation)
- "translationNotes" (brief explanation of translation decisions or register choices)
- "emotion" (detected speaker emotion, e.g. "earnest", "angry", "playful")
- "tone" (detected tone, e.g. "formal", "sarcastic", "casual")
- "translationScore" (a self-evaluation score from 0.0 to 1.0 representing translation quality/confidence)

Example structure:
{{
  "translations": [
    {{
      "id": "some-id-1",
      "translation": "Translated text here",
      "translationNotes": "Preserved informal/teasing tone",
      "emotion": "playful",
      "tone": "casual",
      "translationScore": 0.95
    }}
  ]
}}

Return ONLY valid JSON format conforming to the requested schema. No conversational prefix, suffix, or markdown formatting.

Input:
{bubbles_json}
"""
    return prompt, bubbles_json


# The bare request contract (refusal plan section 3, "Bare means a request contract"): the exact
# region source, the language pair, a minimal instruction and the output/refusal contract. No
# neighbouring regions, page or chapter summary, conversation, glossary, examples, images,
# previous translations or refusal explanations. One constructor for the automatic ladder and the
# manual "No context" redo, so the two cannot drift.
BARE_SYSTEM_PROMPT = """You are a translator.
Translate the one text region you are given into the target language.
Return ONLY valid JSON conforming to the requested schema: a "translations" array with one object
whose "id" is the region's id and whose "translation" is your translation. No other text."""


def bare_translation_request(region_id, text, source_lang="ja", target_lang="en", response_schema=None):
    """(system_prompt, user_prompt, schema) for one region with no context.

    The source is sent exactly as stored: not rewritten, split, encoded or paraphrased. The schema
    is the job's own (``translation_schema(refusal_fields)``), so a bare call can still declare a
    refusal and give its reason.
    """
    schema = response_schema or TRANSLATION_JSON_SCHEMA
    src_name = LANG_MAP.get(source_lang.lower(), source_lang)
    tgt_name = LANG_MAP.get(target_lang.lower(), target_lang)
    system_prompt = BARE_SYSTEM_PROMPT
    if asks_for_refusals(schema):
        system_prompt += "\n" + STRUCTURED_REFUSAL_PROMPT + "\n" + REQUIRED_REFUSAL_FIELDS_PROMPT
    payload = json.dumps([{"id": region_id, "text": text}], ensure_ascii=False)
    user_prompt = f"Translate this text region from {src_name} to {tgt_name}.\n\nInput:\n{payload}\n"
    return system_prompt, user_prompt, schema


def _local_call(prompt, bubbles_json, response_schema, request_id, outcome, model=None):
    """One request to ``model`` on the local runtime, classified like a cloud call.

    The model is passed through: the ladder may have selected a refusal alternate, and asking the
    runtime's default instead would re-ask the model that just declined while attributing the
    answer to the alternate.
    """
    try:
        content = try_local_ai(prompt, bubbles_json, response_schema, request_id=request_id, model=model)
    except Exception as e:
        logger.error(f"[{request_id}] Local LLM call failed: {type(e).__name__}")
        content = None
    if not content:
        outcome["local"] = "no_answer"
        return None
    verdict = classify_structured({}, expected_json=bool(response_schema), content=content)
    if not verdict.usable:
        outcome["verdict"] = verdict
        return None
    return content


def translate_batch_llm(
    regions,
    context_str="",
    response_schema=None,
    request_id=None,
    source_lang="ja",
    target_lang="en",
    provider=None,
    llm_model=None,
    routing_strategy=None,
    use_fallback_models=True,
    last_outcome=None,
):
    """One contextual batch request to one model. The reply text, or None.

    This used to walk every model rung on a None, so a model's decline sent the whole chunk to the
    next ordinary model with full context, and a timeout did the same. Which model is asked next,
    and with what context, is now the refusal ladder's decision (services/translation_recovery.py),
    made per region from what this call came to: ``last_outcome`` receives the call's
    :class:`CallOutcome` as ``"call"``, a ``"verdict"`` for a decline or unreadable reply, and
    ``"answeredBy"`` on an answer. ``use_fallback_models`` is accepted for old callers and unused.
    """
    del use_fallback_models
    if not request_id:
        request_id = str(uuid.uuid4())[:8]
    req_prefix = f"[{request_id}] "
    if last_outcome is None:
        last_outcome = {}

    prompt, bubbles_json = build_batch_prompt(regions, context_str, source_lang, target_lang)
    logger.info(f"{req_prefix}Prompt={PROMPT_VERSION}")

    from worker.config import TL_CONFIG

    provider = provider or TL_CONFIG.provider
    user_model = llm_model or TL_CONFIG.llm_model
    if provider in ("ollama", "lmstudio"):
        res = _local_call(prompt, bubbles_json, response_schema, request_id, last_outcome, model=user_model)
        if res:
            last_outcome["answeredBy"] = (provider, user_model or "local")
        return res
    api_key = TL_CONFIG.resolve_key(provider)
    if not api_key:
        logger.error(f"{req_prefix}No API key for provider '{provider}'")
        return None
    # Room for one visible answer per region when a reasoning effort is set (refusal plan §6).
    with answer_budget(TRANSLATION_TOKENS_PER_REGION * max(1, len(regions))):
        res = try_cloud_ai(
            provider,
            api_key,
            user_model,
            prompt,
            response_schema,
            request_id=request_id,
            routing_strategy=routing_strategy,
            outcome=last_outcome,
        )
    if res:
        last_outcome["answeredBy"] = (provider, user_model)
    return res


def translate_bare(
    region_id,
    text,
    *,
    provider,
    model,
    source_lang="ja",
    target_lang="en",
    response_schema=None,
    request_id=None,
    routing_strategy=None,
    outcome=None,
):
    """One bare request for one region (see :func:`bare_translation_request`). The reply, or None."""
    if outcome is None:
        outcome = {}
    system_prompt, user_prompt, schema = bare_translation_request(
        region_id, text, source_lang, target_lang, response_schema
    )
    if provider in ("ollama", "lmstudio"):
        res = _local_call(system_prompt + "\n\n" + user_prompt, user_prompt, schema, request_id, outcome, model=model)
        if res:
            outcome["answeredBy"] = (provider, model or "local")
        return res
    from worker.config import TL_CONFIG

    api_key = TL_CONFIG.resolve_key(provider)
    if not api_key:
        return None
    client = LLMClient(
        provider=provider, api_key=api_key, model=model, request_id=request_id or "", routing_strategy=routing_strategy
    )
    with answer_budget(TRANSLATION_TOKENS_PER_REGION):
        call = client.call(
            [{"role": "user", "content": user_prompt}], system_prompt=system_prompt, response_schema=schema
        )
    res = _content_of(call, outcome, stage="bare")
    if res:
        outcome["answeredBy"] = (provider, model)
    return res


def try_local_vlm_vision(
    model,
    prompt,
    base64_image,
    response_schema=None,
    system_prompt=None,
    request_id=None,
):
    req_prefix = f"[{request_id}] " if request_id else ""
    local_provider = os.environ.get("LOCAL_LLM_PROVIDER", "ollama").lower().strip()
    local_endpoint = os.environ.get("LOCAL_LLM_ENDPOINT", "").strip()
    if not local_endpoint:
        if local_provider == "ollama":
            local_endpoint = "http://ollama:11434/v1/chat/completions"
        else:
            local_endpoint = "http://host.docker.internal:1234/v1/chat/completions"

    if not local_endpoint.endswith("/v1/chat/completions") and not local_endpoint.endswith("/api/v1/chat"):
        if local_endpoint.endswith("/"):
            local_endpoint += "v1/chat/completions"
        else:
            local_endpoint += "/v1/chat/completions"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ],
        }
    )

    payload = {
        "model": model,
        "messages": messages,
    }

    if response_schema:
        # Same shim/native mismatch as try_local_ai -- this branch was duplicated verbatim.
        payload["response_format"] = {"type": "json_object"}

    from worker.utils.lock import acquire_lock

    try:
        with acquire_lock("local-llm"):
            logger.info(f"{req_prefix}Sending local VLM request to {local_endpoint} using model {model}...")
            start = time.perf_counter()
            response = requests.post(local_endpoint, json=payload, timeout=(10, 45))
            elapsed = time.perf_counter() - start
            logger.info(f"{req_prefix}Local VLM query completed in {elapsed:.2f}s")

            if response.status_code == 200:
                res_json = response.json()
                choice = res_json["choices"][0]["message"]["content"]
                return choice
            else:
                logger.error(f"{req_prefix}Local VLM API returned status {response.status_code}: {response.text}")
    except Exception as e:
        logger.error(f"{req_prefix}Error during local VLM query: {e}")
    return None


def translate_batch_deepl(unmatched_regions, target_lang="en", request_id=None):
    req_prefix = f"[{request_id}] " if request_id else ""
    deepl_key = os.environ.get("DEEPL_API_KEY", os.environ.get("DEEPL_KEY", "")).strip()
    if not deepl_key:
        return None

    if deepl_key.endswith(":fx"):
        url = "https://api-free.deepl.com/v2/translate"
    else:
        url = "https://api.deepl.com/v2/translate"

    try:
        logger.info(f"{req_prefix}Sending batch request of {len(unmatched_regions)} bubbles to DeepL API...")
        headers = {
            "Authorization": f"DeepL-Auth-Key {deepl_key}",
            "Content-Type": "application/json",
        }
        texts = [r["text"] for r in unmatched_regions]
        payload = {"text": texts, "target_lang": target_lang.upper()}

        start = time.perf_counter()
        res = requests.post(url, json=payload, headers=headers, timeout=8)
        elapsed = time.perf_counter() - start
        logger.info(f"{req_prefix}Provider=deepl Model=deepl_batch Time={elapsed:.2f}s")

        if res.status_code == 200:
            res_json = res.json()
            translations = res_json["translations"]
            mapping = {}
            for i, r in enumerate(unmatched_regions):
                mapping[r["id"]] = translations[i]["text"]
            return mapping
        else:
            logger.error(f"{req_prefix}DeepL API returned error: {res.status_code}")
    except Exception as e:
        logger.error(f"{req_prefix}DeepL batch translation failed: {e}")
    return None


def build_context_string(image_info):
    context_str = ""
    if not image_info:
        return context_str

    series_meta = image_info.get("seriesMetadata")
    if series_meta:
        context_str += f"Series Title: {series_meta.get('title')}\n"
        context_str += f"Original Language: {series_meta.get('originalLanguage')}\n"
        if series_meta.get("metadataJson"):
            try:
                meta = series_meta.get("metadataJson")
                if isinstance(meta, str):
                    meta = json.loads(meta)
                context_str += (
                    f"Roster & Editorial Style Guidelines:\n{json.dumps(meta, ensure_ascii=False, indent=2)}\n"
                )
            except Exception:
                context_str += f"Roster & Editorial Style Guidelines:\n{series_meta.get('metadataJson')}\n"

    chapter_sum = image_info.get("chapterSummary")
    if chapter_sum:
        context_str += f"Previous Chapter Summary:\n{chapter_sum}\n"

    prev_text = image_info.get("previousPageText")
    if prev_text:
        if isinstance(prev_text, str) and "|" in prev_text:
            lines = [line.strip() for line in prev_text.split("|") if line.strip()]
            formatted = "\n".join(f"  - {line}" for line in lines)
            context_str += f"Previous Page Dialogue (in reading order):\n{formatted}\n"
        else:
            context_str += f"Previous Page Text/Dialogue Context:\n{prev_text}\n"

    if context_str:
        return f"Narrative and Style Context:\n{context_str}\n---\n"
    return ""
