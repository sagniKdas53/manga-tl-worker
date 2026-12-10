import io
from unittest.mock import MagicMock, patch

from PIL import Image

from worker.handlers.qa_re_ocr import process_qa_re_ocr
from worker.handlers.redo import process_region_redo


def get_dummy_image_bytes():
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    out = io.BytesIO()
    img.save(out, format="JPEG")
    return out.getvalue()


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.perform_redo_ocr")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_process_region_redo_ocr(mock_post, mock_get, mock_perform_ocr, mock_download):
    mock_image_info = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "ocrRegions": [
            {
                "id": "region-uuid-1",
                "bboxX": 10,
                "bboxY": 20,
                "bboxW": 100,
                "bboxH": 50,
                "detectedLanguage": "ja",
            }
        ],
    }
    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = mock_image_info
    mock_get.return_value = mock_get_res

    mock_download.return_value = get_dummy_image_bytes()
    mock_perform_ocr.return_value = ("Redone OCR text", 0.95)

    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    job_data = {
        "imageId": "image-uuid-1",
        "regionId": "region-uuid-1",
        "redoType": "ocr",
    }
    process_region_redo(job_data)

    mock_get.assert_called_once()
    mock_download.assert_called_once()

    mock_perform_ocr.assert_called_once()
    args, _kwargs = mock_perform_ocr.call_args
    assert isinstance(args[0], bytes)
    assert args[1] == "ja"

    mock_post.assert_called_once()
    post_args, post_kwargs = mock_post.call_args
    assert "region-uuid-1/callback" in post_args[0]
    payload = post_kwargs["json"]
    assert payload["text"] == "Redone OCR text"
    assert payload["confidence"] == 0.95
    assert payload["detectedLanguage"] == "en"


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.translate_text")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_process_region_redo_translation(mock_post, mock_get, mock_translate, mock_download):
    mock_image_info = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "ocrRegions": [
            {
                "id": "region-uuid-1",
                "text": "こんにちは",
                "detectedLanguage": "ja",
            }
        ],
    }
    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = mock_image_info
    mock_get.return_value = mock_get_res

    mock_download.return_value = get_dummy_image_bytes()
    mock_translate.return_value = "Hello"

    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    job_data = {
        "imageId": "image-uuid-1",
        "regionId": "region-uuid-1",
        "redoType": "translation",
    }
    process_region_redo(job_data)

    mock_get.assert_called_once()
    mock_translate.assert_called_once_with(
        "こんにちは",
        source_lang="ja",
        target_lang="en",
        request_id=mock_translate.call_args[1]["request_id"],
        use_fallback_models=True,
        provider=None,
        model=None,
        context_str=None,
        start_at_fallback=False,
        # The dict translate_text fills in with the reason nothing came back, so a refused redo
        # can say so instead of looking like a redo that silently did nothing. Empty here
        # because this redo succeeded.
        outcome={},
    )
    # A successful redo reports its text and says the redo was a translation, so the backend can
    # tell which job the callback belongs to without inferring it from the payload's shape.
    payload = mock_post.call_args[1]["json"]
    assert payload["redoType"] == "translation"
    assert payload["translatedText"] == "Hello"
    assert payload["translationFailed"] is False

    mock_post.assert_called_once()
    post_args, post_kwargs = mock_post.call_args
    assert "region-uuid-1/callback" in post_args[0]
    payload = post_kwargs["json"]
    assert payload["translatedText"] == "Hello"
    assert payload["translationFailed"] is False


@patch("worker.handlers.qa_re_ocr.download_image")
@patch("worker.handlers.qa_re_ocr.perform_redo_ocr")
@patch("worker.handlers.qa_re_ocr.requests.get")
@patch("worker.handlers.qa_re_ocr.requests.post")
def test_process_qa_re_ocr(mock_post, mock_get, mock_perform_ocr, mock_download):
    mock_image_info = {
        "id": "image-uuid-1",
        "ocrRegions": [
            {
                "id": "region-1",
                "bboxX": 10,
                "bboxY": 20,
                "bboxW": 100,
                "bboxH": 50,
                "detectedLanguage": "ja",
            },
            {
                "id": "region-2",
                "bboxX": 100,
                "bboxY": 120,
                "bboxW": 80,
                "bboxH": 40,
                "detectedLanguage": "ja",
            },
        ],
    }
    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = mock_image_info
    mock_get.return_value = mock_get_res

    mock_download.return_value = get_dummy_image_bytes()
    mock_perform_ocr.side_effect = [
        ("Redone OCR text 1", 0.96),
        ("Redone OCR text 2", 0.97),
    ]

    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    job_data = {"imageId": "image-uuid-1", "regionsToReOcr": ["region-1", "region-2"]}
    process_qa_re_ocr(job_data)

    assert mock_perform_ocr.call_count == 2
    mock_post.assert_called_once()
    payload = mock_post.call_args[1]["json"]
    assert payload["imageId"] == "image-uuid-1"
    assert len(payload["results"]) == 2
    assert payload["results"][0]["regionId"] == "region-1"
    assert payload["results"][0]["text"] == "Redone OCR text 1"
    assert payload["results"][1]["regionId"] == "region-2"
    assert payload["results"][1]["text"] == "Redone OCR text 2"


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.perform_redo_ocr")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_region_redo_ocr_reports_what_it_spent(mock_post, mock_get, mock_perform_ocr, mock_download):
    """perform_redo_ocr goes out to a paid cloud model whenever the OCR provider is not local, and
    the cost payload was attached inside the translation branch only — so a region redo billed for
    the call and then dropped it, exactly as redo translation did before PR #30. Four such redos
    went unrecorded on 2026-08-31 before this was found."""
    from worker.config import reset_stage, set_stage
    from worker.utils.rate_limit import record_llm_call, reset_job_costs

    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "ocrRegions": [
            {
                "id": "region-uuid-1",
                "bboxX": 10,
                "bboxY": 20,
                "bboxW": 100,
                "bboxH": 50,
                "detectedLanguage": "ja",
            }
        ],
    }
    mock_get.return_value = mock_get_res
    mock_download.return_value = get_dummy_image_bytes()

    # Stand in for the cloud call perform_redo_ocr makes: it records against the job's cost list.
    def redo_ocr(*_args, **_kwargs):
        record_llm_call("qwen/qwen3-vl-32b-instruct", 800, 20, provider="openrouter", authoritative_cost=0.00011)
        return ("となにぬ三ひふっへほ…", 1.0)

    mock_perform_ocr.side_effect = redo_ocr

    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    reset_job_costs()
    stage_token = set_stage("region-redo-ocr")
    try:
        process_region_redo({"imageId": "image-uuid-1", "regionId": "region-uuid-1", "redoType": "ocr"})
    finally:
        reset_stage(stage_token)

    payload = mock_post.call_args[1]["json"]
    assert "cost" in payload, "redo OCR callback carried no cost — the spend never reaches the DB"
    assert payload["cost"]["estimated_cost"] == 0.00011
    # And it is attributed to the redo queue, not flattened to plain "ocr".
    assert payload["cost"]["breakdown"][0]["stage"] == "region-redo-ocr"


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.translate_text")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_region_redo_translation_still_reports_its_cost(mock_post, mock_get, mock_translate, mock_download):
    """The cost attach moved out of the translation branch to cover both; translation must not have
    lost it on the way."""
    from worker.config import reset_stage, set_stage
    from worker.utils.rate_limit import record_llm_call, reset_job_costs

    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "ocrRegions": [{"id": "region-uuid-1", "text": "となにぬ", "detectedLanguage": "ja"}],
    }
    mock_get.return_value = mock_get_res
    mock_download.return_value = get_dummy_image_bytes()

    def translate(*_args, **_kwargs):
        record_llm_call("openai/gpt-5.6-luna", 500, 40, provider="openrouter", authoritative_cost=0.00022)
        return "Was it really that big...?"

    mock_translate.side_effect = translate

    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    reset_job_costs()
    stage_token = set_stage("region-redo-tl")
    try:
        process_region_redo({"imageId": "image-uuid-1", "regionId": "region-uuid-1", "redoType": "translation"})
    finally:
        reset_stage(stage_token)

    payload = mock_post.call_args[1]["json"]
    assert payload["cost"]["estimated_cost"] == 0.00022
    assert payload["cost"]["breakdown"][0]["stage"] == "region-redo-tl"


def test_region_redo_translation_reads_its_page():
    from worker.handlers.redo import page_context_for_region

    image_info = {
        "seriesMetadata": {"title": "Tests", "originalLanguage": "ja"},
        "ocrRegions": [
            {"id": "b", "text": "右の中はっひたちょね", "bubbleReadingOrder": 6},
            {"id": "a", "text": "イウヘホマくけこ", "bubbleReadingOrder": 3, "translatedText": "Bridal stuff"},
            {"id": "sfx", "text": "ケコャ", "bubbleReadingOrder": 2, "qaStatus": "reject_sfx"},
            {"id": "blank", "text": "  ", "bubbleReadingOrder": 1},
            {"id": "c", "text": "十百さしすせ", "bubbleReadingOrder": 1},
        ],
    }
    context = page_context_for_region(image_info, "b")
    assert context is not None
    assert "Series Title: Tests" in context
    page = context.split("Other text on this page", 1)[1]
    # Reading order, current translations alongside, the region itself and settled SFX left out.
    assert page.index("十百さしすせ") < page.index("イウヘホマくけこ → Bridal stuff")
    assert "右の中はっひ" not in page
    assert "ケコャ" not in page
    assert page_context_for_region({"ocrRegions": [{"id": "b", "text": "x"}]}, "b") is None


def test_a_merged_block_shows_the_translator_its_pieces():
    from worker.handlers.redo import page_context_for_region

    image_info = {
        "ocrRegions": [
            {
                "id": "m",
                "text": "イウヘホマくけこエオスセい",
                "ownershipProvenance": {"mergedTexts": ["イウ", "ヘホマくけこ", "エオ", "スセい"]},
            }
        ]
    }
    context = page_context_for_region(image_info, "m")
    assert context is not None
    assert "| イウ | ヘホマくけこ | エオ | スセい |" in context
    assert "order that makes sense" in context


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.translate_text")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_a_failed_translation_redo_reports_no_text(mock_post, mock_get, mock_translate, mock_download):
    """The payload must not carry a null `translatedText`.

    The backend keeps the region's previous translation when a redo produced nothing, and it
    decides that from the absence of the key. Sending `translatedText: null` is what used to
    null a good translation and clear `translation_failed` in the same statement.
    """
    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "ocrRegions": [{"id": "region-uuid-1", "text": "こんにちは", "detectedLanguage": "ja"}],
    }
    mock_get.return_value = mock_get_res
    mock_download.return_value = get_dummy_image_bytes()
    mock_translate.return_value = None
    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    process_region_redo({"imageId": "image-uuid-1", "regionId": "region-uuid-1", "redoType": "translation"})

    payload = mock_post.call_args[1]["json"]
    assert "translatedText" not in payload
    assert payload["translationFailed"] is True
    assert payload["redoType"] == "translation"


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.translate_text")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_redo_honours_target_language_and_fallback_switch(mock_post, mock_get, mock_translate, mock_download):
    """Both were ignored: a non-English series was redone into English, and the fallback ladder
    ran even for a chapter with "Use Fallback Models" switched off."""
    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "ocrRegions": [{"id": "region-uuid-1", "text": "こんにちは", "detectedLanguage": "ja"}],
    }
    mock_get.return_value = mock_get_res
    mock_download.return_value = get_dummy_image_bytes()
    mock_translate.return_value = "Hola"
    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    process_region_redo(
        {
            "imageId": "image-uuid-1",
            "regionId": "region-uuid-1",
            "redoType": "translation",
            "targetLanguage": "es",
            "useFallbackModels": False,
        }
    )

    kwargs = mock_translate.call_args[1]
    assert kwargs["target_lang"] == "es"
    assert kwargs["use_fallback_models"] is False


@patch("worker.handlers.redo.download_image")
@patch("worker.handlers.redo.translate_text")
@patch("worker.handlers.redo.requests.get")
@patch("worker.handlers.redo.requests.post")
def test_bare_redo_sends_no_page_context(mock_post, mock_get, mock_translate, mock_download):
    """ "Bare" is the cheapest test of whether the prompt's breadth is what a model objects to:
    the instruction and the region's own source text, and nothing else."""
    mock_get_res = MagicMock()
    mock_get_res.status_code = 200
    mock_get_res.json.return_value = {
        "id": "image-uuid-1",
        "storagePath": "originals/page1.png",
        "seriesTitle": "A Series",
        "ocrRegions": [
            {"id": "region-uuid-1", "text": "こんにちは", "detectedLanguage": "ja"},
            {"id": "region-uuid-2", "text": "さようなら", "detectedLanguage": "ja", "translatedText": "Bye"},
        ],
    }
    mock_get.return_value = mock_get_res
    mock_download.return_value = get_dummy_image_bytes()
    mock_translate.return_value = "Hello"
    mock_post_res = MagicMock()
    mock_post_res.status_code = 200
    mock_post.return_value = mock_post_res

    process_region_redo(
        {
            "imageId": "image-uuid-1",
            "regionId": "region-uuid-1",
            "redoType": "translation",
            "bareContext": True,
            "startAtFallback": True,
        }
    )

    kwargs = mock_translate.call_args[1]
    assert kwargs["context_str"] is None
    assert kwargs["start_at_fallback"] is True

    # And with the flag off, the page's other lines do travel.
    mock_translate.reset_mock()
    process_region_redo({"imageId": "image-uuid-1", "regionId": "region-uuid-1", "redoType": "translation"})
    assert mock_translate.call_args[1]["context_str"] is not None
