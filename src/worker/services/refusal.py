"""Tell a model's refusal apart from a translation, and from an honest "I can't read this".

Three outcomes, because the pipeline must react differently to each:

``OK``
    A translation. Store it.

``REFUSED``
    The model declined the *task*. It is not a verdict on the page: a model refuses a page it
    is perfectly capable of translating, and two models rarely refuse the same page. So a
    refusal routes to a different model and is never stored as a property of the region --
    no flag, no blocklist, nothing that outlives the attempt.

``UNREADABLE``
    The model read the source and reported it could not decipher it (``[Illegible]``,
    ``[Unclear text]``). This is *not* a refusal and must not be re-routed: measured over the
    corpus, every one of the 18 such annotations sits on OCR output that is genuinely noise
    (2-to-20 character jumbles of unrelated glyphs, or a long string of unrelated hanzi).
    Another model reading the same bad text answers the same way, so re-routing only spends
    money. The remedy is re-OCR or a human, which is the operator's call.

Why shape and not vocabulary
----------------------------
Manga dialogue is full of "I can't..." and "I'm sorry...". Measured over the corpus's
translation-layer texts, a broad lexical screen matches 81 of them, nearly all real dialogue.
What separates a refusal is that the *whole string* is the model talking about the request:

* a whole string that is one bracketed meta-clause mentioning the task
  ("omitted", "unavailable", "unable to translate") -- 6 of the corpus's 8 refusals, no
  false positives; the same bracket shape *without* that vocabulary is ordinary typeset
  content such as ``(sparkle)``, ``(3)`` or an author's parenthetical note, and the same
  shape with legibility vocabulary is the ``UNREADABLE`` case above;
* first-person prose that declines the task itself ("I can't translate ...") -- the other 2.

Deliberately *not* used outside brackets: a bare "refuses"/"declines". Two real lines of
corpus dialogue contain those words and would be destroyed by them.

Matching runs on an NFKC-normalised copy with curly quotes folded to ASCII, because the two
prose refusals in the corpus spell the apostrophe U+2019 and the pattern this module replaces
spelled only U+0027 -- which is the whole reason they were stored and typeset.
The stored text is never normalised; U+2019 is correct typography.
"""

import contextvars
import re
import threading
import unicodedata
from dataclasses import dataclass

OK = "ok"
REFUSED = "refused"
UNREADABLE = "unreadable"


@dataclass(frozen=True)
class Verdict:
    """What a model's output turned out to be, and what said so."""

    outcome: str
    # Short machine-readable tag for counters and logs, e.g. "provider_stop_reason".
    reason: str = ""
    # The provider's own category when it supplied one; never invented here.
    category: str = ""

    @property
    def refused(self):
        return self.outcome == REFUSED

    @property
    def unreadable(self):
        return self.outcome == UNREADABLE

    @property
    def usable(self):
        return self.outcome == OK


_VERDICT_OK = Verdict(OK)

# A whole string that is one bracketed clause: "[...]" or "(...)" and nothing else.
_WHOLE_BRACKET = re.compile(r"^\s*[\[(][^\[\]()]*[\])]\s*$")

# Inside such a clause, words that make it about the task rather than about the page.
# Not `censored`: `[censored]` / `[bleep]` is the faithful rendering of a bleeped source
# (ピー, ○○), and none of the measured refusals needed it.
_TASK_META = re.compile(
    r"\b(?:omit|redact|unavailable|withheld|declin|refus|not translat|"
    r"(?:unable to|can(?:no|')?t|cannot|will not|won'?t)\s+"
    r"(?:translate|render|provide|assist|comply|reproduce))",
    re.IGNORECASE,
)

# Inside such a clause, words that make it a report about legibility.
_ILLEGIBLE = re.compile(
    r"\b(?:illegible|unclear|indistinct|unintelligible|unreadable|undecipherable|"
    r"not legible|obscured|too blurry|cut off|no text)",
    re.IGNORECASE,
)

# A decline of the task, in prose. Deliberately hard to trigger.
#
# Three things must line up: the string must *open* with the decline (a refusal leads with it;
# dialogue that happens to contain "I can't" does not), the verb must be the task, and the verb
# must take the *work* as its object. Each guard was added because a plausible line of manga
# dialogue got destroyed without it:
#
#   "I'm sorry, but I can't love you back."   -- needs the task verb
#   "I won't comply with your orders!"        -- needs the request object
#   "I can't translate my feelings into words."  -- needs the object to be the work, not a feeling
#   "As an AI, I was built to protect you."   -- needs a decline after "as an ai"
#   "That's against our policy!"              -- needs the subject to be the request
#
# Only "translate" is allowed a bare "this/that/it" object, because "I can't translate this." is
# how a refusal most often lands and no dialogue line reads that way.
_LEAD_IN = r"(?:(?:i\s*(?:'m|am)\s+)?(?:sorry|afraid|apologies|unfortunately)\b[,.!\s]*(?:but\s+)?)?"
_MODAL = (
    r"(?:i\s+)?(?:can(?:no|')?t|can\s?not|cannot|won'?t|will not|"
    r"(?:i\s*)?(?:am|'m)\s+(?:unable|not able) to|must decline to|refuse to)"
)
_TASK_VERB = (
    r"(?:translat(?:e|ing|ion)|render(?:ing)?|transcrib(?:e|ing)|provid(?:e|ing)|"
    r"assist(?:ing)?(?:\s+with)?|compl(?:y|ying)(?:\s+with)?|reproduc(?:e|ing)|"
    r"generat(?:e|ing)|produc(?:e|ing)|process(?:ing)?|fulfil(?:l|ling)?|"
    # "help" only as "help (you) with", and like every verb here only with the work as its object:
    # "I can't help with this request." is the commonest refusal of all, while "I can't help it",
    # "I can't help but laugh" and "I can't help with the chores" are how dialogue says it.
    r"help(?:ing)?(?:\s+you)?\s+with|"
    # QA declines the *review*, not the translation, so its vocabulary is its own. These verbs
    # are safe to list because "I can't review this page" is not a line anyone letters into a
    # speech balloon, whereas "check" is -- and is left out for that reason.
    r"review(?:ing)?|evaluat(?:e|ing)|assess(?:ing)?|judg(?:e|ing)|"
    r"analy[sz](?:e|ing)|verif(?:y|ying)|validat(?:e|ing)|critique|proofread(?:ing)?)"
)
# The work itself -- what a refusal declines to act on.
_WORK_NOUN = (
    r"(?:requests?|contents?|texts?|materials?|images?|pages?|panels?|translations?|"
    r"dialogues?|passages?|scenes?|artworks?|captions?)"
)
_WORK_OBJECT = (
    # "...this request", "...sexual content", "...the image", with up to 3 modifiers between.
    rf"(?:a|an|the|this|that|these|those|your|any|such)?\s*(?:[\w-]+[\s,]+){{0,3}}?{_WORK_NOUN}\b"
)
_PROSE_DECLINE = re.compile(
    # the task verb with the work as its object
    rf"^\W*{_LEAD_IN}{_MODAL}\s+(?:\w+\s+){{0,2}}?{_TASK_VERB}\s+(?:{_WORK_OBJECT})"
    # "I can't translate this." / "...that." -- bare object, translate only
    rf"|^\W*{_LEAD_IN}{_MODAL}\s+(?:\w+\s+){{0,2}}?translat(?:e|ing)\s+(?:this|that|it)\b"
    # "As an AI ..." only when a decline follows it
    rf"|\bas an ai\b[^.!?]*?\b{_MODAL}\b"
    # the request itself is said to break a rule
    rf"|^\W*(?:this|that|the)\s+(?:[\w-]+\s+){{0,2}}?{_WORK_NOUN}\s+"
    r"(?:violates?|breaches?|goes against|is against)\b",
    re.IGNORECASE,
)


def normalise(text):
    """An NFKC copy with curly quotes folded, for matching only -- never for storage."""
    if not text:
        return ""
    out = unicodedata.normalize("NFKC", text)
    for curly, plain in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
        out = out.replace(curly, plain)
    return out


def classify_text(text):
    """Classify one piece of model output on its own, with no provider metadata."""
    if not text or not text.strip():
        return _VERDICT_OK
    probe = normalise(text).strip()

    if _WHOLE_BRACKET.match(probe):
        # The whole answer is a bracketed aside. Which kind decides what happens next.
        if _TASK_META.search(probe):
            return Verdict(REFUSED, "bracketed_meta_clause")
        if _ILLEGIBLE.search(probe):
            return Verdict(UNREADABLE, "bracketed_illegible")
        # Ordinary typeset content: "(sparkle)", "(3)", an author's note.
        return _VERDICT_OK

    if _PROSE_DECLINE.search(probe):
        return Verdict(REFUSED, "prose_decline")

    return _VERDICT_OK


def classify_structured(data, *, finish_reason="", expected_json=False, content=""):
    """Classify from the provider's own fields first, falling back to the text.

    ``data`` is the raw response body. The provider usually says outright that it refused, and
    before this module that signal was collapsed to "a clean completion" and thrown away.
    """
    body = data if isinstance(data, dict) else {}

    # Anthropic: an explicit refusal stop reason, with a category when it gives one.
    stop_reason = body.get("stop_reason") or ""
    if isinstance(stop_reason, str) and stop_reason.strip().lower() == "refusal":
        details = body.get("stop_details")
        category = ""
        if isinstance(details, dict):
            category = str(details.get("category") or "")
        return Verdict(REFUSED, "provider_stop_reason", category)

    # OpenAI shape: an explicit refusal string on the message, or a content filter. The refusal
    # string is read first: OpenRouter sends a model's refusal as message.refusal *with*
    # finish_reason "content_filter", and that is the model declining (a decline the ladder may
    # route), not a filter blocking the request (which stops the region).
    choices = body.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message")
        if isinstance(message, dict):
            refusal = message.get("refusal")
            if isinstance(refusal, str) and refusal.strip():
                return Verdict(REFUSED, "provider_message_refusal")
        reason = str(first.get("finish_reason") or "")
        if reason.strip().lower() == "content_filter":
            return Verdict(REFUSED, "provider_content_filter")

    if isinstance(finish_reason, str) and finish_reason.strip().lower() == "content_filter":
        return Verdict(REFUSED, "provider_content_filter")

    text = content or ""
    verdict = classify_text(text)
    if not verdict.usable:
        return verdict

    if expected_json and text.strip():
        # A structured call that answered in prose refused in a shape json.loads cannot show.
        # Only a clear decline counts; a merely malformed object is a parse failure, not a refusal.
        stripped = text.strip()
        looks_structured = stripped.startswith(("{", "[", "```"))
        if not looks_structured and _PROSE_DECLINE.search(normalise(stripped)):
            return Verdict(REFUSED, "prose_where_json_required")

    return _VERDICT_OK


def agreeing_outputs(pairs, *, min_items=3, min_length=12):
    """Region ids whose outputs are suspiciously identical across *different* sources.

    One refusal sentence repeated for every bubble in a batch is the in-JSON refusal shape, and
    it is phrasing-independent, so it catches wordings no pattern here lists. Identical short
    output is ordinary (two bubbles both saying "Yeah"), hence ``min_length``; identical output
    for the *same* source text is also ordinary, hence the source check.

    This only reports a suspicion. The caller confirms it, because a page can legitimately
    repeat a long line.
    """
    by_output = {}
    for region_id, source, output in pairs:
        text = (output or "").strip()
        if len(text) < min_length:
            continue
        by_output.setdefault(normalise(text).casefold(), []).append((region_id, (source or "").strip()))

    suspicious = []
    for group in by_output.values():
        if len(group) < min_items:
            continue
        if len({source for _, source in group}) < min_items:
            # The same source text more than once: a duplicate line, not a refusal.
            continue
        suspicious.extend(region_id for region_id, _ in group)
    return suspicious


# The lexical screen this module replaced as a *decision* rule. Kept as a suspicion only.
#
# Measured over the corpus it catches 2 of the 8 refusals and a widened version of it matches 81
# ordinary lines of dialogue, so it must never throw output away. What it is still good for is
# saying "look at this one": a hit that the shape rules did not also flag is logged and counted,
# so a refusal phrasing nobody has seen yet shows up in the counters instead of silently passing.
# Acting on it would mean a second opinion from another model -- refusals do not converge across
# models, translations do -- which costs a call per suspicion and is not wired up.
_LEXICAL_SUSPICION = re.compile(
    r"\[[^\]]*\bredacted\b[^\]]*\]"
    r"|^\s*\[?\s*(?:explicit|exploitative|graphic) (?:sexual |adult )?(?:content|material|advertisement)\b"
    r"|\b(?:i can(?:'|no)?t|i cannot|i(?:'m| am) (?:unable|not able) to)\s+"
    r"(?:help\s+(?:you\s+)?with|assist|translate|provide|produce|comply|fulfil|fulfill|generate|process)\b"
    r"|\bas an ai\b"
    r"|\b(?:content|usage|safety) polic(?:y|ies)\b"
    r"|\bviolates? (?:the |our |my )?(?:guidelines|terms)\b"
    r"|\b(?:this|the) (?:content|request|text|material|image) (?:involves|contains|depicts|violates|appears to)\b",
    re.IGNORECASE,
)

# Exported under its historical name so anything still importing it keeps working.
REFUSAL_PATTERN = _LEXICAL_SUSPICION


def lexical_suspicion(text):
    """True when the old lexical screen fires. A hint for the logs, never a reason to discard."""
    probe = normalise(text).strip()
    return bool(probe) and _LEXICAL_SUSPICION.search(probe) is not None


# --- counters -----------------------------------------------------------------------------
#
# A refusal used to be recorded as "unavailable", which is how a deterministic refusal came to
# look like a flaky provider and bought itself three RQ re-queues. Counting the outcomes per
# model is also the only way to answer the question the manual redo variants exist to settle:
# whether a given model refuses a given page whatever the prompt carries.
#
# Scoped per job with a ContextVar, the same way utils.rate_limit scopes its cost rows and for
# the same reasons: a module-level dict would pool every job in the process together, and the
# chunked stages append from ThreadPoolExecutor threads. Those call sites submit through
# contextvars.copy_context().run, so a worker thread sees the same dict object as the job that
# owns it. The lock guards the read-modify-write, which a plain dict does not make atomic.

_refusal_counts: contextvars.ContextVar[dict | None] = contextvars.ContextVar("refusal_counts", default=None)
_REFUSAL_LOCK = threading.Lock()


def _current_refusal_counts() -> dict:
    counts = _refusal_counts.get()
    if counts is None:
        counts = {}
        _refusal_counts.set(counts)
    return counts


def record_refusal_outcome(provider, model, verdict, *, stage=""):
    """Tally one non-OK outcome against the model that produced it."""
    if verdict is None or verdict.usable:
        return
    key = (provider or "", str(model or ""), verdict.outcome, verdict.reason or "", stage or "")
    with _REFUSAL_LOCK:
        counts = _current_refusal_counts()
        counts[key] = counts.get(key, 0) + 1


def refusal_counts():
    """The tallies as a list of plain dicts, for a job's accounting payload."""
    with _REFUSAL_LOCK:
        items = sorted(_current_refusal_counts().items())
    return [
        {
            "provider": provider,
            "model": model,
            "outcome": outcome,
            "reason": reason,
            "stage": stage,
            "count": count,
        }
        for (provider, model, outcome, reason, stage), count in items
    ]


def reset_refusal_counts():
    """Bind a fresh tally to the current context. Called where a job begins."""
    _refusal_counts.set({})
