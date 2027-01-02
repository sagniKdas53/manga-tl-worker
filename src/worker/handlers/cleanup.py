"""Sequential R3 cleanup job handler.

OCR records cleanup eligibility only.  This handler owns the single CTD pass, asset upload, and
explicit per-region outcome for the immutable cleanup payload.
"""

import hashlib
import io
import logging
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import requests

from worker.config import CALLBACK_URL, CLEANUP_HALO_GROW, backend_headers, minio_client
from worker.job_attempt import record_progress
from worker.services.cleanup_reconstruct import (
    CleanupConfig,
    CleanupResult,
    CleanupUncertain,
    reconstruct_region,
)
from worker.services.cleanup_review import assess_empty_mask
from worker.utils.lock import acquire_lock

logger = logging.getLogger(__name__)


def _asset_fields(result: CleanupResult, page_id: str) -> dict:
    """Use the established content-addressed scene-asset upload seam."""
    mask_sha = hashlib.sha256(result.mask_png).hexdigest()
    patch_sha = hashlib.sha256(result.patch_png).hexdigest()
    for digest, payload in ((mask_sha, result.mask_png), (patch_sha, result.patch_png)):
        minio_client.put_object(
            "manga-library",
            f"scene-assets/{page_id}/{digest}.png",
            io.BytesIO(payload),
            len(payload),
            content_type="image/png",
        )
    return {
        "cleanupMaskAssetId": f"mask-{mask_sha}",
        "cleanupMaskSha256": mask_sha,
        "cleanupMaskByteLength": len(result.mask_png),
        "cleanupPatchAssetId": f"patch-{patch_sha}",
        "cleanupPatchSha256": patch_sha,
        "cleanupPatchByteLength": len(result.patch_png),
        "cleanupBounds": result.bounds,
        "cleanupGeneratorSha256": result.generator_sha256,
        "cleanupDiagnostics": result.diagnostics,
    }


def _download_verified_source(job_data: dict) -> np.ndarray:
    image_url = job_data.get("imageUrl")
    source_sha256 = job_data.get("sourceSha256")
    if not isinstance(image_url, str) or not image_url:
        raise ValueError("cleanup job is missing immutable imageUrl")
    if not isinstance(source_sha256, str) or len(source_sha256) != 64:
        raise ValueError("cleanup job is missing immutable sourceSha256")
    response = requests.get(image_url, timeout=(5, 60))
    if response.status_code == 403:
        # Manual retries can outlive the presigned URL. Read the same object through our
        # configured store, still requiring the dispatched immutable content digest below.
        path = unquote(urlparse(image_url).path).lstrip("/")
        bucket, separator, key = path.partition("/")
        if bucket != "manga-library" or not separator or not key:
            response.raise_for_status()
            raise ValueError("cleanup source URL has no recognized storage object")
        stored = minio_client.get_object(bucket, key)
        try:
            source = stored.read()
        finally:
            stored.close()
            stored.release_conn()
    else:
        response.raise_for_status()
        source = response.content
    actual = hashlib.sha256(source).hexdigest()
    if actual.lower() != source_sha256.lower():
        raise ValueError("downloaded source does not match sourceSha256")
    image = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("downloaded source is not a decodable image")
    return image


def _region_result(region: object, status: str, diagnostics: list[str], **fields) -> dict:
    """One outcome, always echoing the identity it was dispatched with.

    Every dispatched region gets exactly one of these, whatever happened to it. The backend
    accounts the response against its own list and treats a missing region as a failed cleanup,
    so silently dropping one here would only turn a visible failure into a withheld translation.
    """
    if not isinstance(region, dict):
        return {"regionId": None, "inputDigest": None, "status": "failed", "diagnostics": diagnostics}
    return {
        "regionId": region.get("regionId"),
        "inputDigest": region.get("inputDigest"),
        "status": status,
        "diagnostics": diagnostics,
        **fields,
    }


def _geometry(region: dict) -> tuple[float, float, float, float] | None:
    """The region's box as four real numbers, or None if the payload did not carry one."""
    values = []
    for key in ("x", "y", "width", "height"):
        value = region.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        values.append(float(value))
    return values[0], values[1], values[2], values[3]


def halo_grow_for(job_data: dict) -> bool:
    """Whether cleanup erases the outline or glow round lettering on art: the job's
    `cleanupHaloGrow` (System Settings, or a series/chapter override), else CLEANUP_HALO_GROW for a
    job queued before that setting existed.
    """
    value = job_data.get("cleanupHaloGrow")
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    return CLEANUP_HALO_GROW


def _process_region(
    image: np.ndarray,
    page_id: str,
    region: object,
    source_language="ja",
    ocr_model="",
    mode="auto",
    config: CleanupConfig | None = None,
) -> dict:
    if not isinstance(region, dict):
        return _region_result(region, "failed", ["invalid cleanup region payload"])
    if region.get("policyAction") == "exclude":
        # SFX and anything else policy keeps are never typeset, so their source lettering must
        # stay on the page. An exclusion is a complete outcome, not a skipped one.
        return _region_result(region, "excluded", ["cleanup excluded by immutable policy"])
    if region.get("policyAction") != "replace":
        return _region_result(region, "failed", ["unknown cleanup policyAction"])
    if not isinstance(region.get("regionId"), str) or not isinstance(region.get("inputDigest"), str):
        return _region_result(region, "failed", ["cleanup region lacks immutable identity"])
    geometry = _geometry(region)
    if geometry is None:
        return _region_result(region, "failed", ["cleanup region lacks usable geometry"])
    try:
        # OCR can ask for a redraw on a region it knows a flat fill would damage. A mode the user
        # picked wins over it.
        region_mode = "aot" if mode == "auto" and region.get("cleanupMode") == "aot" else mode
        result = reconstruct_region(image, *geometry, mode=region_mode, config=config)
        if result is None:
            # A degenerate crop or model failure is distinct from an uncertain empty mask.
            # R2's flat-plate/halo behaviour for this region
            # still renders, but it is not cleanup, so it is not reported as cleanup.
            return _region_result(region, "failed", ["CTD/reconstruction produced no cleanup artifact"])
        fields = _asset_fields(result, page_id)
        status = "degraded" if any("fallback" in diagnostic for diagnostic in result.diagnostics) else "complete"
        return _region_result(region, status, result.diagnostics, **fields)
    except CleanupUncertain as exc:
        diagnostics = assess_empty_mask(image, geometry, source_language, ocr_model, region.get("ocrText") or "")
        return _region_result(region, "uncertain", [str(exc), *diagnostics])
    except Exception as exc:
        logger.warning("[Cleanup] region %s failed: %s", region.get("regionId"), exc)
        return _region_result(region, "failed", [str(exc)])


def process_cleanup(job_data: dict) -> None:
    """Process regions in immutable payload order, without cache reuse or parallel CTD calls."""
    # Cheapest possible place to notice this attempt is void: the source download is a whole page
    # and the region loop is minutes of CTD. `record_progress` and `backend_headers` both check
    # again later; this one just avoids paying for a page nobody will accept.
    record_progress()
    page_id = job_data.get("pageId")
    regions = job_data.get("cleanupRegions")
    if not isinstance(page_id, str) or not page_id:
        raise ValueError("cleanup job is missing pageId")
    if not isinstance(regions, list):
        raise ValueError("cleanup job is missing immutable cleanupRegions list")

    mode = str(job_data.get("cleanupMode") or "auto").strip().lower()
    if mode == "off":
        # Cleanup switched off for this chapter/series/globally: no CTD, no patches. Reported as
        # the complete "excluded" outcome, so translation proceeds and nothing is flagged for
        # review; the text is drawn over the source with its halo, as before R3.
        outcomes = [
            _region_result(region, "excluded", ["cleanup mode off: source pixels kept, no patch"])
            if isinstance(region, dict)
            else _region_result(region, "failed", ["invalid cleanup region payload"])
            for region in regions
        ]
    else:
        try:
            image = _download_verified_source(job_data)
        except Exception as exc:
            logger.warning("[Cleanup] source verification failed: %s", exc)
            outcomes = [_region_result(region, "failed", [str(exc)]) for region in regions]
        else:
            outcomes = []
            # One config per job: the halo switch also picks the recipe the patch records.
            config = CleanupConfig(halo_grow=halo_grow_for(job_data))
            # node_scoped, and the same lock name process_ocr uses. Before R3 this CTD/AOT work ran
            # *inside* the OCR job and was covered by that lock; moving it to its own job would
            # otherwise let a cleanup page and an OCR page run their local models concurrently on
            # one host, which is the CPU/RAM overload the lock exists to prevent. MAX_HEAVY_SLOTS
            # bounds one container; this bounds the machine.
            with acquire_lock("ocr", node_scoped=True):
                for region in regions:
                    outcomes.append(
                        _process_region(
                            image,
                            page_id,
                            region,
                            job_data.get("sourceLanguage") or "ja",
                            job_data.get("ocrModel") or "",
                            mode=mode,
                            config=config,
                        )
                    )
                    # Cleanup is the longest stage on the page and makes no network calls while
                    # it runs, so the per-region tick is the only thing that distinguishes
                    # "working" from "hung" in the backend's progress counter.
                    record_progress()

    callback_payload = {
        "jobId": job_data.get("jobId"),
        "imageId": job_data.get("imageId"),
        "pageId": page_id,
        "attempt": job_data.get("attempt"),
        "inputGeneration": job_data.get("inputGeneration"),
        "leaseToken": job_data.get("leaseToken"),
        "cleanupInputDigest": job_data.get("cleanupInputDigest"),
        "regions": outcomes,
    }
    response = requests.post(
        f"{CALLBACK_URL}/cleanup", json=callback_payload, headers=backend_headers(), timeout=(5, 30)
    )
    response.raise_for_status()
