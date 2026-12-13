import logging

import cv2
import numpy as np
import requests

from worker.config import CALLBACK_URL, backend_headers
from worker.services.ocr import perform_redo_ocr
from worker.utils.image import download_image
from worker.utils.text import detect_language

logger = logging.getLogger(__name__)


def process_qa_re_ocr(job_data):
    image_id = job_data.get("imageId")
    region_ids = job_data.get("regionsToReOcr", [])

    logger.info(f"[QA Re-OCR] Processing image {image_id} for regions: {region_ids}")

    if not image_id or not region_ids:
        logger.warning("[QA Re-OCR] Missing imageId or regionsToReOcr")
        return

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
            logger.error(f"[QA Re-OCR] Failed to get image info: {res.status_code}")
            return
        image_info = res.json()
        ocr_regions = image_info.get("ocrRegions", [])
    except Exception as e:
        logger.error(f"[QA Re-OCR] Error fetching image details: {e}")
        raise

    # Filter regions
    target_regions = [r for r in ocr_regions if r["id"] in region_ids]
    if not target_regions:
        logger.info("[QA Re-OCR] No matching regions found in image details")
        return

    try:
        img_bytes = download_image(image_info)
    except Exception as e:
        logger.error(f"[QA Re-OCR] Error downloading image: {e}")
        raise

    results = []

    try:
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        img_h, img_w = img.shape[:2]

        for region in target_regions:
            try:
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

                    qa_feedback = region.get("qaFeedback")
                    text, confidence = perform_redo_ocr(
                        crop_bytes, region["detectedLanguage"], qa_feedback, job_data=job_data
                    )
                    detected_lang = detect_language(text)

                    results.append(
                        {
                            "regionId": region["id"],
                            "text": text,
                            "confidence": confidence,
                            "detectedLanguage": detected_lang,
                        }
                    )
                    logger.info(f"[QA Re-OCR] Region {region['id']} success: '{text}' (conf={confidence})")
            except Exception as e:
                logger.error(f"[QA Re-OCR] Failed to OCR region {region['id']}: {e}")

    except Exception as e:
        logger.error(f"[QA Re-OCR] Error during batch OCR process: {e}")
        raise

    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": image_id,
        "pageId": page_id,
        "results": results,
    }

    # This handler calls a VLM like every other stage but reported no cost at all, so re-OCR spend
    # was invisible in both the database and the dashboard.
    from worker.utils.rate_limit import build_cost_payload, format_cost, get_job_costs

    cost_payload = build_cost_payload(get_job_costs())
    if cost_payload:
        callback_payload["cost"] = cost_payload
        cost_str = format_cost(cost_payload.get("estimated_cost"))
        if cost_payload["unknown_calls"]:
            cost_str += f" ({cost_payload['unknown_calls']} of {len(cost_payload['breakdown'])} calls unpriced)"
        logger.info(
            f"[QA Re-OCR] Re-OCR job estimated cost: {cost_str} "
            f"(Tokens: in={cost_payload['prompt_tokens']}, out={cost_payload['completion_tokens']})"
        )

    try:
        callback_url = f"{CALLBACK_URL}/qa-re-ocr"
        res = requests.post(callback_url, json=callback_payload, headers=backend_headers(), timeout=(5, 30))
        res.raise_for_status()
        logger.debug(f"[QA Re-OCR] Callback status code: {res.status_code}")
    except Exception as e:
        logger.error(f"[QA Re-OCR] Failed to post callback: {e}")
        raise
