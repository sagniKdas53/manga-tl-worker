"""Configuration parameters and initialization for the unified workers."""

import contextvars
import json
import logging
import os
import re

import redis
from minio import Minio

# Configure structured logging
TRACE_LEVEL_NUM = 5
logging.TRACE = TRACE_LEVEL_NUM  # type: ignore
logging.addLevelName(TRACE_LEVEL_NUM, "TRACE")


def trace(self, message, *args, **kws):
    """Log a message with TRACE level."""
    if self.isEnabledFor(TRACE_LEVEL_NUM):
        self._log(TRACE_LEVEL_NUM, message, args, **kws)  # type: ignore


logging.Logger.trace = trace  # type: ignore

# The pipeline's trace id for whatever job this thread is currently running, or "" between jobs.
#
# The backend has minted one id per pipeline for some time (JobCoordinatorService, keyed in Redis
# under pipeline:trace:<imageId>) and ships it in every job payload as "traceId" — the worker simply
# never read it. Setting it here, from the one place every job enters (process_job_rq), is what lets
# a single page's six stages be grepped out of both containers' logs with one string.
#
# A ContextVar rather than a global because jobs run concurrently (CONCURRENT_JOBS defaults to 5);
# each worker thread gets its own value with no locking.
_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="")


def set_trace_id(trace_id):
    """Bind a pipeline trace id to the current job context. Returns the reset token."""
    return _trace_id.set(str(trace_id) if trace_id else "")


def reset_trace_id(token):
    """Unbind, restoring whatever was bound before. Pair with the token from set_trace_id."""
    try:
        _trace_id.reset(token)
    except ValueError:
        # The token belongs to another context (the job ran on a different thread than it started
        # on). Clearing outright is the safe fallback: an unset id is correct-but-empty, a stale one
        # mislabels the next job.
        _trace_id.set("")


def get_trace_id() -> str:
    return _trace_id.get()


# Which pipeline step the current job belongs to ("ocr", "translation", "qa", ...), or "" between
# jobs. job_costs.stage was added in PR #110 and every row since has been NULL: record_llm_call
# defaults it to "", and the shared helpers that do the spending (LLMClient, services/translation.py)
# are called by translation, QA and redo alike — so no caller could supply a stage without every
# caller supplying one.
#
# Binding it here costs the call sites nothing. The queue name IS the stage, so process_job_rq
# derives it with a removeprefix and there is no mapping table to keep in step.
_stage: contextvars.ContextVar[str] = contextvars.ContextVar("stage", default="")

# OpenRouter's sticky-routing key for the current job: one per chapter and stage. Price routing
# moves each call to whichever host is cheapest, and every host keeps its own prompt cache, so
# repeat prompts missed the cache: GLM 5.3 Flash alternated Novita / StreamLake with no cache hit,
# and with one session_id stayed on StreamLake and cached 2,752 of 2,779 tokens, 78% cheaper per
# call (measured 2026-10-06). Bound in process_job_rq beside the trace id and stage.
_llm_session: contextvars.ContextVar[str] = contextvars.ContextVar("llm_session", default="")


def set_llm_session(session):
    """Bind the OpenRouter session_id for the current job. Returns the reset token."""
    return _llm_session.set(str(session)[:256] if session else "")


def reset_llm_session(token):
    """Unbind; pair with the token from set_llm_session."""
    try:
        _llm_session.reset(token)
    except ValueError:
        _llm_session.set("")


def get_llm_session() -> str:
    return _llm_session.get()


def set_stage(stage):
    """Bind the pipeline stage for the current job. Returns the reset token."""
    return _stage.set(str(stage) if stage else "")


def reset_stage(token):
    """Unbind, restoring whatever was bound before. Pair with the token from set_stage."""
    try:
        _stage.reset(token)
    except ValueError:
        # Same thread-migration case as reset_trace_id: an unset stage is correct-but-empty, a
        # stale one bills the next job's calls to this job's step.
        _stage.set("")


def get_stage() -> str:
    return _stage.get()


class _TraceIdFilter(logging.Filter):
    """Injects ``trace`` into every record so the formatter can print it unconditionally.

    Shortened to 8 characters to match the backend's log pattern: a full UUID on every line wraps in
    Dozzle and buys nothing at this cardinality. Records emitted outside a job (startup, the health
    endpoint, model loading) get dashes, which keeps the columns aligned.
    """

    def filter(self, record):
        tid = _trace_id.get()
        record.trace = tid[:8] if tid else "--------"
        return True


class _HealthProbeFilter(logging.Filter):
    """Drops uvicorn's access line for the container healthcheck.

    That probe runs every 5 seconds and produced 733 lines in a 65-minute window — more lines than
    the worker logged at WARNING and ERROR combined, all of them saying 200. A *failing* probe is
    still visible: it shows up as the container going unhealthy in `docker ps`.
    """

    def filter(self, record):
        return "/health" not in record.getMessage()


LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
level = TRACE_LEVEL_NUM if LOG_LEVEL == "TRACE" else getattr(logging, LOG_LEVEL, logging.INFO)

_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] [%(trace)s] %(message)s"))
_handler.addFilter(_TraceIdFilter())
logging.basicConfig(level=level, handlers=[_handler], force=True)

# Suppress noisy third-party loggers that flood output at DEBUG level
for _noisy_logger in ("PIL", "PIL.PngImagePlugin"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)
# urllib3 logs a line per connection and a line per request at DEBUG. With six stages per page each
# making several backend calls, that was a large share of the worker's DEBUG output and none of it
# says anything the handlers' own logging does not.
logging.getLogger("urllib3.connectionpool").setLevel(logging.INFO)
logging.getLogger("uvicorn.access").addFilter(_HealthProbeFilter())
# Routes warnings.warn() through logging instead of straight to stderr, so Paddle's and PIL's
# UserWarnings arrive levelled and carrying a trace id like everything else. What remains unlevelled
# after this is native output from Paddle's C++ layer, which Python cannot intercept.
logging.captureWarnings(True)

logger = logging.getLogger("translation")

# Cap on a single logged payload, in characters. 0 disables truncation.
#
# The QA handler dumps its full region metadata and the model's full response at DEBUG, which is
# genuinely what you want when the thing under investigation is a prompt — but at 19 KB on one line
# it makes every *other* DEBUG line unreadable, and running the worker at DEBUG is the normal
# configuration here. Truncating by default keeps DEBUG usable; set LOG_PAYLOAD_MAX_CHARS=0 for the
# sessions where the whole blob is the point.
LOG_PAYLOAD_MAX_CHARS = int(os.environ.get("LOG_PAYLOAD_MAX_CHARS", "2000"))


_URL_SECRET_RE = re.compile(r"([?&](?:key|api_key|apikey|access_token|token)=)([^&\s\"']+)", re.I)
_BEARER_RE = re.compile(r"(Bearer\s+)([A-Za-z0-9._\-]{8,})", re.I)


def redact(text):
    """Strip credentials out of a string before it is logged.

    Aimed at exception text. ``requests`` puts the request URL into the string form of its
    exceptions — ``400 Client Error: Bad Request for url: https://...?key=<secret>`` — so any
    ``logger.error(f"... failed: {e}")` on a provider call writes the key to the log verbatim, in
    full, at a level nothing suppresses. Verified: the key survives str(e) intact.

    One provider path builds such a URL today (the direct Gemini endpoint in services/ocr.py takes
    its key as `?key=`; every other provider sends an Authorization header). That path is not
    reachable in this deployment — the configured `google/gemini-*` models are served through
    OpenRouter — but it is live in the code and would start leaking the moment a direct Gemini key
    is configured. Moving that key to the `x-goog-api-key` header is the root-cause fix and is
    tracked in TODO.md; this is the belt to its braces, and it covers any future caller that logs an
    exception carrying a URL secret without having to remember this rule.
    """
    if not text:
        return text
    text = _URL_SECRET_RE.sub(r"\1<redacted>", str(text))
    return _BEARER_RE.sub(r"\1<redacted>", text)


def log_payload(value, indent=2):
    """Render ``value`` for a log line, JSON-encoding it and truncating to a readable length."""
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, indent=indent)
        except (TypeError, ValueError):
            value = repr(value)
    if LOG_PAYLOAD_MAX_CHARS and len(value) > LOG_PAYLOAD_MAX_CHARS:
        omitted = len(value) - LOG_PAYLOAD_MAX_CHARS
        return (
            f"{value[:LOG_PAYLOAD_MAX_CHARS]}\n"
            f"… [{omitted} more chars; set LOG_PAYLOAD_MAX_CHARS=0 for the full payload]"
        )
    return value


def _is_sensitive(path: str) -> bool:
    sensitive_patterns = [".ssh", ".aws", ".env"]
    return any(pattern in path for pattern in sensitive_patterns)


def _load_docker_secrets():
    """Load secrets into os.environ.

    PRECEDENCE & RESOLUTION ORDER:
    1. Initial container environment variables (populated from .env via docker-compose).
    2. DOCKER_SECRETS_JSON (secrets/api_keys.json): Overwrites matching keys in os.environ.
       If a key is present in secrets/api_keys.json, its value takes precedence over .env.
       If a key is omitted or empty in secrets/api_keys.json, the value from .env is preserved.
    3. Individual *_FILE secrets: Overwrite keys only if they were not already loaded from JSON.
    """
    import json

    loaded_from_json = set()
    secrets_json = os.environ.get("DOCKER_SECRETS_JSON")
    if secrets_json:
        resolved_json_path = os.path.realpath(secrets_json)
        if not _is_sensitive(resolved_json_path) and os.path.exists(resolved_json_path):
            try:
                with open(resolved_json_path) as f:
                    secrets = json.load(f)
                    for k, v in secrets.items():
                        # Override container environment variables with values from secrets/api_keys.json
                        os.environ[k] = str(v)
                        loaded_from_json.add(k)
            except Exception as e:
                logging.error(f"Failed to load DOCKER_SECRETS_JSON: {e}")

    for k, v in list(os.environ.items()):
        if k.endswith("_FILE") and v:
            real_key = k[:-5]
            if real_key not in loaded_from_json:
                resolved_v = os.path.realpath(v)
                if not _is_sensitive(resolved_v) and os.path.exists(resolved_v):
                    try:
                        with open(resolved_v) as f:
                            os.environ[real_key] = f.read().strip()
                    except Exception as e:
                        logging.error(f"Failed to read secret file for {k}: {e}")


_load_docker_secrets()


# Connection Configs
REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", 6379))
REDIS_DB = int(os.environ.get("REDIS_DB", 0))
MINIO_ENDPOINT = os.environ.get("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.environ.get("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.environ.get("MINIO_SECRET_KEY", "minioadmin")
MINIO_SECURE = os.environ.get("MINIO_SECURE", "false").lower() == "true"
RENDER_CACHE_DIR = os.environ.get("RENDER_CACHE_DIR", "/app/data/rendered_cache")

ENABLE_QA_AUDIT_CACHE = os.environ.get("ENABLE_QA_AUDIT_CACHE", "false").lower() in (
    "true",
    "1",
    "yes",
)
QA_AUDIT_CACHE_DIR = os.environ.get("QA_AUDIT_CACHE_DIR", "/app/data/qa_audit")


# Ask the model to declare a refusal in the response instead of writing one into the
# translation.
#
# An experiment, and off by default. Today a refusal has to be recognised from the shape of the
# text, because the model puts its decline where the translation belongs -- all eight refusals in
# the corpus were stored and typeset as if they were translations. A declared `refused` flag with
# the model's own `refusalReason` would be unambiguous, and it would tell the user *why* the model
# says it declined, which no amount of shape-matching can.
#
# The risk is the opposite one: handing a model an explicit refusal channel can invite it to use
# the channel. A model that would have translated a page may decline it once declining is one
# field away. Structured and prose refusals are counted under separate reasons so a measured
# before/after answers that, rather than a guess. Shape-matching stays on either way: a model
# that ignores the flag and writes prose is still caught.
#
# Three settings, so the channel can be A/B tested on the hosts that refuse most:
#   off       no refusal fields; refusals are found from the text alone
#   optional  the fields may be sent ("true" means this, as it did when this was on/off)
#   required  every region carries both fields, false and "" when it was translated
# Strict hosts cannot express "optional": their format makes every key required, so there
# `optional` behaves as `required`. Compare `off` with `required`.
def _refusal_channel(raw: str) -> str:
    value = raw.strip().lower()
    if value == "required":
        return "required"
    if value in ("optional", "true", "1", "yes", "on"):
        return "optional"
    return "off"


TL_REFUSAL_CHANNEL = _refusal_channel(os.environ.get("TL_STRUCTURED_REFUSAL", "off"))

# Send vision QA a sheet of per-region crop pairs instead of the whole page beside the whole
# render.
#
# Both hybrid and VLM mode build one image: the full original page and the full rendered page
# pasted side by side, JPEG q85, with no crop and no downscale. It is the only place in the
# pipeline that transmits a complete page -- every OCR path sends region crops -- and it is the
# transmission a model is most likely to decline, because the whole plate is in frame including
# everything the regions are not. A model that refuses the sheet has refused far less of the page.
#
# Off by default until the refusal rates are measured side by side; a crop sheet is a different
# picture, and whether it judges typesetting as well as the full page is a separate question from
# whether it is refused less often.
QA_VLM_TILED = os.environ.get("QA_VLM_TILED", "false").lower() in (
    "true",
    "1",
    "yes",
)
# Pixels of artwork kept around each region's box, so the model can see whether text collides
# with its surroundings rather than only what is inside the box.
QA_VLM_TILE_MARGIN = int(os.environ.get("QA_VLM_TILE_MARGIN", "24"))

# Callback & Auth Configs
CALLBACK_URL = os.environ.get("BACKEND_CALLBACK_URL", "http://localhost:8080/api/internal/jobs/callback")
INTERNAL_API_TOKEN = os.environ.get("INTERNAL_API_TOKEN", "")
BACKEND_HEADERS = {"X-Internal-Token": INTERNAL_API_TOKEN} if INTERNAL_API_TOKEN else {}


def backend_headers():
    """Auth headers for a backend call, plus the current pipeline trace id.

    The backend's TraceIdFilter reads ``X-Trace-Id`` and binds it for the life of the request, so
    the six callbacks and status PATCHes a page generates land in the backend's log under the same
    id the worker is logging — which is the whole point of carrying it. Falls back to the bare auth
    headers outside a job context, where there is no trace to send.

    Prefer this over the ``BACKEND_HEADERS`` dict for any request made while handling a job.
    """
    from worker.job_attempt import attempt_headers

    headers = {**BACKEND_HEADERS, **attempt_headers()}
    if _trace_id.get():
        headers["X-Trace-Id"] = _trace_id.get()
    return headers


# Service Settings
RATE_LIMIT = os.environ.get("RATE_LIMIT", "").strip()
# Default: 1 hour in seconds
MODEL_TTL = int(os.environ.get("MODEL_TTL", "3600"))
HEALTH_PORT = int(os.environ.get("HEALTH_PORT", "8000"))
# How many of one page's translation chunks run concurrently against the cloud provider. These
# are independent requests -- the context string is built once, upfront, from the page manifest,
# not accumulated chunk-by-chunk -- so there is no ordering dependency between them. Reinstated
# 2026-09-21: a July 2026 refactor ("Phase 2 ... deprecating CLOUD_CONCURRENCY") removed this env
# var and hardcoded the executor to max_workers=1, silently serializing every multi-chunk page
# (measured: a 7-chunk page ran its chunks back-to-back with ~0 idle gap between them, so total
# translation time was ~7x one chunk's own reasoning-heavy latency). Only bounds concurrency
# within one page's own translation job, not across jobs (that is CONCURRENT_JOBS).
CLOUD_CONCURRENCY = int(os.environ.get("CLOUD_CONCURRENCY", "2"))

# Clients
redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    db=REDIS_DB,
    socket_timeout=15,
    socket_connect_timeout=5,
    socket_keepalive=True,
    # Valkey 8 supports RESP2; redis-py 8 otherwise enables Redis-only
    # maintenance notifications through RESP3 during connection setup.
    protocol=2,
)

minio_client = Minio(
    MINIO_ENDPOINT,
    access_key=MINIO_ACCESS_KEY,
    secret_key=MINIO_SECRET_KEY,
    secure=False,
)

# YOLO Speech Bubble Segmentation Configs
YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "")
if not YOLO_MODEL_PATH:
    LOCAL_PATH = (
        "/home/sagnik/Projects/docker-composes/manga-library/data/worker/huggingface/models/yolo11n_bubble.onnx"
    )
    # AUDIT-D2: the container no longer runs as root, so the cache lives under the
    # worker user's home rather than /root.
    DOCKER_PATH = "/home/worker/.cache/huggingface/models/yolo11n_bubble.onnx"
    YOLO_MODEL_PATH = LOCAL_PATH if os.path.exists(LOCAL_PATH) else DOCKER_PATH

YOLO_CONF_THRESHOLD = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.25"))
YOLO_INPUT_SIZE = int(os.environ.get("YOLO_INPUT_SIZE", "1280"))
YOLO_MASK_EROSION = int(os.environ.get("YOLO_MASK_EROSION", "3"))
YOLO_PINNED_CHECKSUM = "c9208cb610aa35b8f8dc7ef0890182322992a43399a853093ad5d04a3764af4f"
YOLO_FALLBACK_MODE = os.environ.get("YOLO_FALLBACK_MODE", "opencv").lower()

# CTD (comic-text-detector) glyph-mask config -- R3 glyph-mask cleanup. Only the `seg` head
# subgraph is shipped (`ctd_seg_dyn.onnx`): the published model's YOLO/line-map heads are
# removed and the input made spatially dynamic, per docs/archive/ctd_mask_validation_2026-08-26.md.
CTD_MODEL_PATH = os.environ.get("CTD_MODEL_PATH", "")
if not CTD_MODEL_PATH:
    LOCAL_PATH = "/home/sagnik/Projects/docker-composes/manga-library/data/bootstrap/ctd_seg_dyn.onnx"
    DOCKER_PATH = "/home/worker/.cache/huggingface/models/ctd_seg_dyn.onnx"
    CTD_MODEL_PATH = LOCAL_PATH if os.path.exists(LOCAL_PATH) else DOCKER_PATH

# 0.3, not the published default of 0.5: light-on-dark recall moves 26.6 points across
# 0.3-0.7 in the validated measurement -- a confidence-calibration gap, not a detection one.
CTD_CONF_THRESHOLD = float(os.environ.get("CTD_CONF_THRESHOLD", "0.3"))
CTD_PINNED_CHECKSUM = "a0e08c52bdd493e795ee5572a973f5ea6a4630f068e1c229bf23f41796929de9"

# AOT GAN inpainting config -- R3's textured/artwork-background reconstruction candidate,
# used for crops where `_pixel_spread` reports a structured (non-flat) interior; TELEA
# handles flat interiors directly via cv2 and needs no model.
AOT_MODEL_PATH = os.environ.get("AOT_MODEL_PATH", "")
if not AOT_MODEL_PATH:
    LOCAL_PATH = "/home/sagnik/Projects/docker-composes/manga-library/data/bootstrap/lama_aot.onnx"
    DOCKER_PATH = "/home/worker/.cache/huggingface/models/lama_aot.onnx"
    AOT_MODEL_PATH = LOCAL_PATH if os.path.exists(LOCAL_PATH) else DOCKER_PATH

AOT_PINNED_CHECKSUM = "c5965aca4e5ffa8269051dca1fc30e379d2bded46e0a55366e299ade47086cfc"

# Which ONNX Runtime execution provider runs the local models (YOLO, CTD, AOT). "auto" (default)
# uses Intel's OpenVINO provider when the installed onnxruntime build has it and falls back to the
# stock CPU provider otherwise; "cpu" forces the stock provider. Masks are identical either way
# (IoU 1.000 on the R3 fixtures). Every session also flushes denormals to zero, which is most of the
# speed (CTD ~45x); OpenVINO adds ~1.5x on top (services/onnx_session.py, measured 2026-09-26).
ONNX_EXECUTION_PROVIDER = os.environ.get("ONNX_EXECUTION_PROVIDER", "auto").strip().lower()

# When YOLO is active but matched no bubble to a text fragment, try the OpenCV contour search on
# that fragment before giving up and using the raw text bbox as the "bubble".
#
# Off by default, because measurement says it recovers almost nothing. The original number behind
# this flag -- "a usable containing shape for ~48% of unmatched fragments, median 2.6x wider" --
# counted results that were the contour search's own crop window. Free-floating text sits on the
# page background, the background is what the threshold finds, and that blob has no boundary inside
# the crop, so its bounding box comes back as the crop: text bbox + 2 * pad, which is where a
# "median 2.6x wider" for a 40px pad on a ~50px-wide column comes from. Re-measured over 300 such
# regions with that case excluded, acceptance is 1 in 300 (0.3%), not 48%.
#
# The guard now lives in contour_bubble_for_unmatched, so turning this back on cannot reintroduce
# window geometry -- but a 0.3% hit rate does not pay for a contour search per unmatched fragment.
BUBBLE_CONTOUR_FALLBACK = os.environ.get("BUBBLE_CONTOUR_FALLBACK", "false").lower() in ("1", "true", "yes", "on")

# Guards on an accepted contour. Growth and page-fraction caps come from the original sweep; both
# were near-inert on their own, since a crop window passes them by construction.
BUBBLE_CONTOUR_MAX_GROWTH = float(os.environ.get("BUBBLE_CONTOUR_MAX_GROWTH", "5.0"))
BUBBLE_CONTOUR_MAX_PAGE_FRACTION = float(os.environ.get("BUBBLE_CONTOUR_MAX_PAGE_FRACTION", "0.35"))

# D1/D3 (docs/render_quality_gap_2026-08-05.md): a flat median-colour fill only disguises a region
# that is actually close to flat. Above this per-channel median absolute deviation the sampled
# area has real detail (line art, screentone, a picture frame) and painting one colour over it is
# a paint bucket, not erasure -- worst on free-floating text, which has no balloon interior to be
# flat in the first place. MAD rather than stddev because a handful of anti-aliased text-edge
# pixels in the sample would otherwise spike a plain stddev on an otherwise-flat region; taken
# per-channel and maxed rather than over the flattened array, because a saturated solid colour
# (e.g. pure blue) has large B-vs-R separation despite being spatially perfectly flat. A starting
# guess, not yet measured against an annotated set the way WAIST_MAX_SOLIDITY was.
BACKGROUND_FILL_MAX_SPREAD = float(os.environ.get("BACKGROUND_FILL_MAX_SPREAD", "20.0"))

# Cleanup's halo growth (`CleanupConfig.halo_grow`): when on, the outline or glow left round
# lettering on artwork joins the erase mask. The job's `cleanupHaloGrow` (System Settings, or a
# series/chapter override) wins; this is the value for a job queued before that setting existed.
# "false" gives exactly the masks and patches cleanup made before halo growth existed.
CLEANUP_HALO_GROW = os.environ.get("CLEANUP_HALO_GROW", "true").lower() in ("1", "true", "yes", "on")

# R1 (docs/issues.md): a balloon has to contain the text it is the balloon for.
#
# Fragments are assigned to whichever YOLO mask they overlap most, and "most" was the only test --
# any overlap at all won, and the winner's geometry was then accepted as the region's balloon. YOLO
# is a single-class segmenter and fires on the white *stroke* drawn around unenclosed lettering,
# which is a text-shaped blob sitting exactly on the text. sample10's 千っか is the case: the
# accepted "balloon" was 0.60x the area of its own text, so a white glyph-shaped slab was painted
# onto a yellow burst and "WAIT!" was set in the sliver left over.
#
# **Measured over all 40 corpus pages, 2026-08-13, and the first version of this test was wrong.**
# It asked only "does the balloon cover its text", at 0.75. Coverage turns out to have no threshold
# in it: over 351 elements the values run smoothly from 0.005 to 1.0 with no gap, verified-correct
# rejections sit anywhere from 0.005 to 0.749, and probable false positives interleave with them
# throughout. At 0.75 it flagged 19 elements, of which roughly half read as ordinary dialogue in a
# real balloon whose merged text box simply overhangs the outline.
#
# What does separate them is that there are two distinct failures, and coverage only sees part of
# each:
#
# - **a stroke mistaken for a balloon.** YOLO fires on the white outline drawn around unenclosed
#   lettering, which is a text-shaped blob sitting exactly on the text, so the "balloon" ends up
#   entirely *inside* its own text box. A container cannot be contained by its contents. Over the
#   corpus this flags 5 of 239 real contours at 0.95 and every one is correct: sample10's 千っか and
#   its dark-panel twin, page 19's `WAARU (CLANG)` and `IMAJI (MENTAL IMAGE)`, and page 20's
#   vertical column on bare white panel. The next value down is 0.936 and is genuine dialogue.
# - **a balloon assigned to text it barely touches.** Assignment is by greatest overlap with no
#   floor, so a region can be handed a balloon that overlaps it by half a percent. Below 0.25 the
#   corpus holds 5 elements — `综`, `写`, `*`, `Meya Me (GULP GULP)`, `So… (sound of conclusion)` —
#   all junk or sfx, and the next value up is 0.476.
#
# Together they flag ~10 of 239 (4%) against the first version's 19, and every one has been looked
# at. Only apply these to a *detected* contour: a 4-point polygon is the raw OCR rectangle standing
# in for a balloon, and it is engulfed by its own text by construction.
BUBBLE_MIN_TEXT_COVERAGE = float(os.environ.get("BUBBLE_MIN_TEXT_COVERAGE", "0.25"))
BUBBLE_MAX_SELF_CONTAINMENT = float(os.environ.get("BUBBLE_MAX_SELF_CONTAINMENT", "0.95"))

# R2 (docs/issues.md): what to do for a region that has no flat colour to match.
#
# Returning None meant "draw nothing", which put English on top of unerased Japanese -- the worst
# of the available outcomes, and the one thing no reference output ever does. mangatranslator.ai
# does not erase sample10's yellow blanket lettering better than we can; it declines to erase it
# and draws a new flat balloon over it instead. This is that: cover the source text with a
# synthesized balloon in the region's dominant colour.
#
# Dominant, not median: the median of a shaded yellow blanket is a muddy mid-tone, while the
# quantised mode is the yellow a reader would name. Bin width 16 over each channel.
COVER_FILL_ENABLED = os.environ.get("COVER_FILL_ENABLED", "true").lower() in ("1", "true", "yes", "on")
COVER_FILL_QUANT = int(os.environ.get("COVER_FILL_QUANT", "16"))
# Padding around the source text's extent, as a fraction of the shorter side of that extent.
COVER_FILL_PAD_FRACTION = float(os.environ.get("COVER_FILL_PAD_FRACTION", "0.18"))
# How far outside the text box to sample for that dominant colour. Sampling *inside* the box
# samples the lettering: unenclosed manga text carries a thick white stroke so it reads against
# artwork, and on sample10's yellow blanket that stroke is the most common colour in the box --
# which made "the region's dominant colour" come back white. Wider than the drawn margin, so the
# sample is background rather than the edge of the shape about to be painted.
COVER_FILL_RING_FRACTION = float(os.environ.get("COVER_FILL_RING_FRACTION", "0.35"))

# Minimum WCAG contrast between lettering and the backdrop under it before the renderer overrides
# the text colour. 3.0 is the large-text threshold, and lettering sized to fill a balloon is large
# text. Only reached because R2 introduced backdrops sampled from artwork: a text colour is chosen
# without reference to the fill, so a balloon covering a dark panel arrived as black on near-black.
CONTRAST_FLOOR = float(os.environ.get("CONTRAST_FLOOR", "3.0"))

# R3 (docs/issues.md): sound effects and unreadable regions are not dialogue.
#
# The references leave sfx in the artwork untouched. We typeset them, and when the recogniser
# misreads one the translator turns the garbage into a confident sentence and we paint a slab on
# the artwork to hold it -- sample10's misread `cu3gichi` became "Deadline countdown activated!".
TYPESET_SFX = os.environ.get("TYPESET_SFX", "false").lower() in ("1", "true", "yes", "on")
# A region with no balloon *and* a recogniser this unsure of itself is not a line of dialogue.
# Both halves are required: unenclosed lettering read confidently is real dialogue (sample10's
# yellow blanket), and a low score inside a balloon is still a line somebody said.
JUNK_REGION_MIN_CONFIDENCE = float(os.environ.get("JUNK_REGION_MIN_CONFIDENCE", "0.55"))

# --- Fragment grouping -----------------------------------------------------------------------
#
# How OCR line fragments are grouped into regions. All four values were measured over seven
# hand-annotated pages and validated over all forty corpus pages; see
# docs/region_waist_probe_2026-08-09.md and corpus/runs/2026-08-09/region-grouping/.
#
# Proximity budget, as a multiple of the estimated character size: "join two fragments if the
# white space between them is under this many characters wide". 0.35 replaces a hardcoded 2.0 on
# the in-bubble path -- at 2.0 two touching balloons inside one YOLO blob are always joined, which
# fuses two speakers into one translation unit and one flat fill. Over the annotated pages this
# alone takes mergers 17 -> 5.
OCR_MERGE_THRESHOLD = float(os.environ.get("OCR_MERGE_THRESHOLD", "0.35"))

# Clearance veto. Two fragments inside one pinched balloon mask are kept apart when the path
# between them squeezes within this many characters of the outline -- the geometric waist where
# two balloons touch. Distance alone cannot separate those cases: within-balloon gaps (0.3-1
# character) and cross-balloon gaps (1-2) overlap. Set to 0 to disable.
OCR_WAIST_GATE = float(os.environ.get("OCR_WAIST_GATE", "1.0"))

# ...but only inside masks below this solidity (area / convex hull area). A convex mask has no
# waist to find and measuring one produces noise: below 0.90 the veto was exact on 8/8 annotated
# bubbles, above 0.95 it was worse than distance.
OCR_WAIST_MAX_SOLIDITY = float(os.environ.get("OCR_WAIST_MAX_SOLIDITY", "0.90"))

# Where text orientation comes from. "vote" derives it from the fragments' own aspect ratios;
# "reading_direction" reads it off the binding direction, which is BUG-6 -- binding direction is
# which way pages turn, not which way text runs, so every horizontally-set Japanese page got
# vertical geometry and its whole page collapsed into one or two regions (sample23: 2 regions
# where there are 17).
OCR_ORIENTATION = os.environ.get("OCR_ORIENTATION", "vote").strip().lower()

# Largest share of the page one merged region may cover (tracker R2 gate: no patch larger than a
# quarter of the page). A component whose union box exceeds it is regrouped at a tighter budget;
# see fragment_grouping._split_oversized. sample83's three free-standing columns chained into one
# 1011x1617 region on a 1412x2000 page (57.9 %) and that region became the flat plate over most
# of the art. Set to 0 to disable.
OCR_COMPONENT_MAX_AREA_FRACTION = float(os.environ.get("OCR_COMPONENT_MAX_AREA_FRACTION", "0.25"))

# AUDIT-R21: join the pieces OCR broke one line into before the owner veto's continuity test.
# When a column is read as イウ | ヘホマくけこ, the top piece's neighbour is the next column, the
# lateral-overlap check fails, and the whole balloon is split into one region per piece (4Oct
# ch. 1 p. 3: seven regions for one sentence). On by default since 2026-10-05; "false" restores
# the old veto. Over the 2026-08-09 hand labels it changes nothing; every balloon it changed on
# the dev stack's 4Oct and Tests pages became the one text unit it is.
OCR_JOIN_SPLIT_LINES = os.environ.get("OCR_JOIN_SPLIT_LINES", "true").strip().lower() in ("1", "true", "yes")

# E2 (#180): set each region's angle from its OCR pieces (services/text_angle.py), so tilted text
# comes out tilted. The job's `ocrTextAngle` (System Settings, or a series/chapter override) wins;
# this is the value for a job queued before that setting existed. On by default (owner, D4,
# 2026-10-10); "false" leaves every region level, as before.
OCR_TEXT_ANGLE = os.environ.get("OCR_TEXT_ANGLE", "true").strip().lower() in ("1", "true", "yes")

# AUDIT-R21: when the owner veto rejects a balloon's group, cut it where its lines break and keep
# the runs on either side (each must pass the veto again) instead of splitting it into single
# pieces. chrome-box TELEA p. 2: an aside set lower beside a two-column sentence (川やうえゆよ)
# split the sentence too. "false" restores single pieces.
OCR_SPLIT_VETOED_AT_BREAKS = os.environ.get("OCR_SPLIT_VETOED_AT_BREAKS", "true").strip().lower() in (
    "1",
    "true",
    "yes",
)

# Order a joined region's text line by line instead of by -x then y: columns right to left,
# horizontal lines top to bottom. The old sort scrambled horizontal groups (Tests ch. 4 p. 63's
# three-line caption read 1, 3, 2; 4Oct p. 3's watermark) and a broken column whose lower piece is
# narrower (小イウ | きく read "きく小イウ"). "false" restores the old order.
OCR_LINE_READING_ORDER = os.environ.get("OCR_LINE_READING_ORDER", "true").strip().lower() in ("1", "true", "yes")

# AUDIT-R21: two lines side by side (sharing half their length) closer than this many characters
# are exempt from the clearance veto -- there is no room for two balloon outlines between them.
# A narrow balloon (4Oct p. 17, 254 px wide) is under one character deep everywhere, so the veto
# split its two columns 9 px apart. 0 disables (the veto then applies to them, as before). 0.2
# keeps the veto's one correct catch on the hand labels (sample9, corners clipping) and the
# quarter-character gap its own tests treat as room for a wall.
OCR_WAIST_ADJACENT_LINE_GAP = float(os.environ.get("OCR_WAIST_ADJACENT_LINE_GAP", "0.2"))

# B3: the owner veto accepts a balloon's lines when they form one connected chain, even if a pair of
# neighbours across the reading direction does not overlap. A balloon set as two paragraphs, one
# higher than the other (ja/sample78 「とょっな下左ぃ」 over 「ぬね十百うえ百っおたちょ？」), was vetoed
# into three regions. Measured 2026-10-06: of the 22 corpus test pages only that balloon changes;
# the guard pages (fused balloons 174, 218, 3, 30, 24) and the 2026-08-09 hand labels (4,097
# pairs, 0 false merges) do not. "false" restores the neighbour-by-neighbour check.
OCR_STAGGERED_LINES = os.environ.get("OCR_STAGGERED_LINES", "true").strip().lower() in ("1", "true", "yes")

# B3b: inside one balloon, two groups are joined when their pieces, regrouped on their own with this
# bigger budget (in characters), make one group. The 0.35 budget leaves real gaps of 0.8-2
# characters between a balloon's columns (ja/sample27, 25, 258) and the hole a column the OCR
# missed leaves (sample153, 136). The owner veto, the waist veto and the orientation vote still
# apply to the pair, and the budget never reaches pieces outside it. 0 turns the pass off.
OCR_BALLOON_JOIN_BUDGET = float(os.environ.get("OCR_BALLOON_JOIN_BUDGET", "1.5"))

# ...unless one connected ink stroke in the gap between the two groups reaches this many characters
# along the line: a balloon outline drawn between two speakers, straight or sloped. Measured
# 2026-10-06 (chrome-box captures and the 40 cached corpus pages): the fused bracket balloons of
# ja/sample24 have a 5.2-6.4 character stroke between them; every gap B3b joins has at most 2.1
# (sample218's two jagged balloons, the owner's call: join), the rest at most 1.0.
OCR_BALLOON_WALL_STROKE = float(os.environ.get("OCR_BALLOON_WALL_STROKE", "3.0"))

# ...and never into a group of more than this many lines. One speaker's balloons drawn as one
# connected shape look like one balloon by geometry and by pixels: ja/sample9's three overlapping
# balloons (7, 6 and 3 columns of separate paragraphs) would become one 16-column region set across
# all three. Every join the 2026-10-06 test pages want holds at most 8 (sample258's 4 + 4). Fitted to
# that one counterexample; raise it if a real balloon of more lines stays split.
OCR_BALLOON_JOIN_MAX_LINES = int(os.environ.get("OCR_BALLOON_JOIN_MAX_LINES", "8"))

# B5: text no balloon holds is grouped by distance alone, and the "is this one text" decision was
# recorded but never applied, so a speech column chained with misreads of the art (chrome-box
# sample218 p. 9: one 1140 x 1995 region typeset under its balloon), and a stat table chained
# with the paragraph beside it (sample4, "grouped too much"). With this on, the no-balloon path
# applies the decision's direction and angle checks plus a character-size check (the missing
# balloon and a free layout are not held against it): a group whose lines mix directions, disagree
# in angle or change character size is cut, by size first, then by direction, then square pieces
# off, then at its line breaks. "false" restores distance alone.
OCR_NO_BALLOON_VETO = os.environ.get("OCR_NO_BALLOON_VETO", "true").strip().lower() in ("1", "true", "yes")

# ...where "changes character size" means the sorted sizes jump by more than this factor. The widest
# spread inside one text over the 61 hand-labelled multi-piece texts is 1.8x; sample218's speech to
# its misreads is 2.57x. Ruby (furigana, about half its base text) was not in the labels: if ruby
# comes apart from its text on the no-balloon path, this is the setting. 0 turns the size cut off.
OCR_NO_BALLOON_SIZE_RATIO = float(os.environ.get("OCR_NO_BALLOON_SIZE_RATIO", "2.2"))
# #321: outside a balloon, cut vertical text where the columns' tops jump by this many column widths:
# the speaker changes there (`split_at_column_steps`). 0 turns it off. A region it cut carries
# `splitBy: column-step` on its pieces.
OCR_NO_BALLOON_COLUMN_STEP = float(os.environ.get("OCR_NO_BALLOON_COLUMN_STEP", "2.5"))

# Never group text that no balloon holds across the gutter of a two-page spread. ja/sample93's
# shout on the left page and speech on the right came back as one region. A page counts as a
# spread when it is at least OCR_SPREAD_MIN_ASPECT times as wide as it is tall and a vertical edge
# near the centre covers OCR_SPREAD_SEAM_COVERAGE of its height (sample93 0.96; the highest wide
# single illustration in the corpus, sample92's checked wall, 0.81). "false" turns it off.
# F5 (#244): measure the room beside a text unit that shares a detector box, and record it on the
# region (`ownershipProvenance.textRoom`), for the backend's text box. "false" stops recording it, and
# the backend then keeps today's box. See `services/text_room.py`.
OCR_TEXT_ROOM = os.environ.get("OCR_TEXT_ROOM", "true").strip().lower() in ("1", "true", "yes")
OCR_SPREAD_GUTTER = os.environ.get("OCR_SPREAD_GUTTER", "true").strip().lower() in ("1", "true", "yes")
OCR_SPREAD_MIN_ASPECT = float(os.environ.get("OCR_SPREAD_MIN_ASPECT", "1.2"))
OCR_SPREAD_SEAM_COVERAGE = float(os.environ.get("OCR_SPREAD_SEAM_COVERAGE", "0.85"))


def is_usable_model(model):
    """A model id counts as usable only if it is a real, non-sentinel value."""
    if not model or not isinstance(model, str):
        return False
    m = model.strip()
    if not m:
        return False
    return m.lower() != "n/a" and m not in ("default", "inherit") and "[ORPHANED]" not in m


# Model Configuration
class ModelConfig:
    def __init__(
        self,
        provider_env: str,
        llm_env: str = "",
        vlm_env: str = "",
        llm_list_env: str = "",
        vlm_list_env: str = "",
    ):
        self.provider = os.environ.get(provider_env, "").lower().strip()
        self.llm_model = os.environ.get(llm_env, "").strip()
        self.vlm_model = os.environ.get(vlm_env, "").strip()

        llm_list_raw = os.environ.get(llm_list_env, "").strip() if llm_list_env else ""
        self.llm_model_list = [x.strip() for x in llm_list_raw.split(",") if x.strip()] if llm_list_raw else []

        vlm_list_raw = os.environ.get(vlm_list_env, "").strip() if vlm_list_env else ""
        self.vlm_model_list = [x.strip() for x in vlm_list_raw.split(",") if x.strip()] if vlm_list_raw else []

    def resolve_key(self, provider: str | None = None) -> str:
        prov = (provider or self.provider or "").lower().strip()
        if not prov:
            return ""
        from worker.provider_config import get_config_loader

        loader = get_config_loader()
        if prov in loader.providers and loader.providers[prov].api_key:
            return loader.providers[prov].api_key

        env_var_map = {
            "openrouter": ["OPENROUTER_API_KEY", "API_KEY"],
            "gemini": ["GEMINI_API_KEY", "API_KEY"],
            "nvidia": ["NVIDIA_API_KEY", "API_KEY"],
            "anthropic": ["ANTHROPIC_API_KEY", "API_KEY"],
            "openai": ["OPENAI_API_KEY", "API_KEY"],
            "neurometric": ["NEUROMETRIC_API_KEY", "API_KEY"],
        }
        candidates = env_var_map.get(prov, ["API_KEY"])
        for var in candidates:
            val = os.environ.get(var, "").strip()
            if val:
                return val
        return ""


OCR_CONFIG = ModelConfig(
    provider_env="OCR_MODEL_PROVIDER",
    vlm_env="OCR_VLM_MODEL",
    vlm_list_env="OCR_VLM_MODEL_LIST",
)

TL_CONFIG = ModelConfig(
    provider_env="TL_MODEL_PROVIDER",
    llm_env="TL_LLM_MODEL",
    llm_list_env="TL_LLM_MODEL_LIST",
)

QA_CONFIG = ModelConfig(
    provider_env="QA_MODEL_PROVIDER",
    llm_env="QA_LLM_MODEL",
    vlm_env="QA_VLM_MODEL",
    llm_list_env="QA_LLM_MODEL_LIST",
    vlm_list_env="QA_VLM_MODEL_LIST",
)

# Vision-QA models tried, in order, after the page's own model and QA_VLM_MODEL when those refuse
# the page, return nothing, or leave regions unjudged. Comma-separated; empty keeps the old
# single fallback to QA_VLM_MODEL.
QA_VLM_FALLBACK_MODELS = [m.strip() for m in os.environ.get("QA_VLM_FALLBACK_MODELS", "").split(",") if m.strip()]

# The translation model a job on the global default (TL_LLM_MODEL) falls back to, on the same
# provider. A pinned model falls back to TL_LLM_MODEL; one already on it had no fallback at all.
# Empty keeps that.
TL_FALLBACK_MODEL = os.environ.get("TL_FALLBACK_MODEL", "").strip()

# OpenRouter hosts to route to. Cheapest-first routing ranks hosts by prompt price, and on
# 2026-10-06 the cheapest were fp4 builds that ignored the reasoning budget or crawled: DeepSeek V4
# Flash on OpenInference spent all 8,192 output tokens on reasoning (no translation, 216 s a call),
# Relace and OpenInference reasoned 2-3x past a 512-token budget on V4 and V4.1 Flash at 4-50x the
# cost of fp8 hosts, Wafer spent 6,600-8,192 tokens reasoning on GLM 5.3 Flash and V4.1 Flash
# (153-277 s, two truncated), and MiMo V2.6 Flash on Darkbloom ran at 15-28 tokens/s. Comma-separated;
# empty sends no filter. OPENROUTER_QUANTIZATIONS keeps "unknown" because Google and others
# publish no precision.
OPENROUTER_QUANTIZATIONS = [
    q.strip()
    for q in os.environ.get("OPENROUTER_QUANTIZATIONS", "fp8,mxfp8,fp16,bf16,fp32,unknown").split(",")
    if q.strip()
]
OPENROUTER_IGNORE_PROVIDERS = [
    p.strip()
    for p in os.environ.get("OPENROUTER_IGNORE_PROVIDERS", "relace,open-inference,wafer").split(",")
    if p.strip()
]
# A call that sends a schema goes only to hosts that support every parameter it sends, so a host
# without structured outputs cannot quietly drop the schema.
OPENROUTER_REQUIRE_PARAMETERS = os.environ.get("OPENROUTER_REQUIRE_PARAMETERS", "true").strip().lower() in (
    "1",
    "true",
    "yes",
)

LOCAL_LLM_PROVIDER = os.environ.get("LOCAL_LLM_PROVIDER", "").strip()
LOCAL_LLM_ENDPOINT = os.environ.get("LOCAL_LLM_ENDPOINT", "").strip()
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "").strip()
LOCAL_VLM_MODEL = os.environ.get("LOCAL_VLM_MODEL", "").strip()

# QA Configuration
# Modes: "none" = skip QA, "llm" = text-only LLM review,
# "vlm" = full vision review, "auto" = auto-detect based on capabilities.
# Every paged QA job carries its own qaMode from the backend (Settings, or a chapter or series
# override), and that is the one way to choose it. This value is only the fallback for a job that
# carries none. It used to come from a QA_MODE env var, which looked like a switch but was ignored
# for every real job (manga-tl#318), so it is no longer read.
QA_MODE = "auto"

# QA Mode Auto-Detection Logic:
# Decides between "vlm", "llm", or "none" dynamically at startup
# based on configured models and key states.
# Respects the DISABLE_LOCAL_LLM configuration (ignoring local LLM/VLM models if disabled).
if QA_MODE == "auto":
    disable_local = os.environ.get("DISABLE_LOCAL_LLM", "").strip().lower() in (
        "true",
        "1",
        "yes",
    )
    effective_local_vlm = "" if disable_local else LOCAL_VLM_MODEL
    effective_local_llm = "" if disable_local else LOCAL_LLM_MODEL

    # Detect VLM capability (usable Cloud VLM or effective local VLM)
    has_vlm = (
        is_usable_model(QA_CONFIG.vlm_model)
        or is_usable_model(OCR_CONFIG.vlm_model)
        or is_usable_model(effective_local_vlm)
    )

    # Detect LLM capability (usable Cloud LLM with provider or effective local LLM)
    has_llm = is_usable_model(QA_CONFIG.llm_model) or is_usable_model(effective_local_llm)

    if has_vlm:
        QA_MODE = "vlm"
    elif (QA_CONFIG.provider and has_llm) or is_usable_model(effective_local_llm):
        QA_MODE = "llm"
    else:
        QA_MODE = "none"


def publish_provider_config() -> None:
    """Publish the resolved provider/model map to Redis for the backend to read.

    Call this from the worker *service* startup only — never at import time. The published map is
    the sole source of the backend's provider list, and it is filtered to providers this process
    has API keys for. A host-run script (a probe, a benchmark) that imports any worker module pulls
    in this one transitively; if that import published, it would overwrite the deployment's config
    with whatever that shell's environment happened to hold. With no keys exported that is just the
    keyless `local` provider, which empties every provider dropdown in the settings UI.
    """
    try:
        from worker.provider_config import get_config_loader

        get_config_loader().publish_config_to_redis(redis_client)
    except Exception as _e:
        logger.warning(f"Could not publish provider config to Redis at startup: {_e}")


# Validate and fetch openrouter costs on startup
if OCR_CONFIG.provider == "openrouter" or TL_CONFIG.provider == "openrouter" or QA_CONFIG.provider == "openrouter":
    from worker.utils.rate_limit import update_model_costs

    models_to_check = []
    if TL_CONFIG.llm_model:
        models_to_check.append(TL_CONFIG.llm_model)
    if OCR_CONFIG.vlm_model:
        models_to_check.append(OCR_CONFIG.vlm_model)
    if QA_CONFIG.llm_model:
        models_to_check.append(QA_CONFIG.llm_model)
    if QA_CONFIG.vlm_model:
        models_to_check.append(QA_CONFIG.vlm_model)

    if models_to_check:
        try:
            update_model_costs(list(set(models_to_check)))
        except ValueError as e:
            logger.critical(f"Startup failed: {e}")
            import sys

            sys.exit(1)

    # The fallback lists are reachable models too, and an unpriced one is recorded as "cost
    # unknown" for every call it serves — google/gemini-3.5-flash sits in all four lists and is the
    # most expensive model the worker can reach. Price them, but not the way the primaries are
    # priced: there are ~15 of them at a 10s timeout each, and this module is imported
    # synchronously at boot. So off-thread, and non-fatal — a fallback that OpenRouter cannot serve
    # is a warning, not a reason to refuse to start.
    fallback_models = set()
    for _cfg in (TL_CONFIG, OCR_CONFIG, QA_CONFIG):
        fallback_models.update(_cfg.llm_model_list)
        fallback_models.update(_cfg.vlm_model_list)
    fallback_models.difference_update(models_to_check)

    if fallback_models:
        import threading

        def _prime_fallback_costs(models):
            try:
                update_model_costs(models, fatal=False)
            except Exception as _e:
                logger.warning(f"Could not prime fallback model costs: {_e}")

        threading.Thread(
            target=_prime_fallback_costs,
            args=(sorted(fallback_models),),
            daemon=True,
            name="prime-fallback-costs",
        ).start()
