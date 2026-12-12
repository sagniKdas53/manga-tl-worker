"""Whether a job's result callback has already settled the job on the backend.

Refusal plan §5, one terminal writer. The backend finishes a translation or QA job inside the
transaction that applies its callback, and may finish it as FAILED or NEEDS_REVIEW. A COMPLETED
PATCH sent after that is at best redundant and at worst an attempt to turn FAILED into COMPLETED,
so ``process_job_rq`` sends none once a handler has marked its callback accepted here. A handler
that returns without a callback (nothing to translate, a skipped page) leaves this unset, and the
trailing PATCH still finishes the job.

A context variable, bound per job in ``process_job_rq``: jobs run concurrently on reused threads.
"""

from contextvars import ContextVar, Token

_settled: ContextVar[bool] = ContextVar("job_settled_by_callback", default=False)


def begin_job() -> Token[bool]:
    return _settled.set(False)


def end_job(token: Token[bool]) -> None:
    _settled.reset(token)


def mark_settled_by_callback() -> None:
    _settled.set(True)


def settled_by_callback() -> bool:
    return _settled.get()
