from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Callable
import uuid

MAX_STORED_JOBS = 500
MAX_WORKERS = 2

_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS)
_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
_lock = Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _prune_old_jobs_locked() -> None:
    while len(_jobs) > MAX_STORED_JOBS:
        _jobs.popitem(last=False)


def submit_job(worker_fn: Callable[..., Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Queues an analysis task in the background worker pool and returns job metadata immediately."""
    job_id = str(uuid.uuid4())
    created_at = _utc_now_iso()

    with _lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "created_at": created_at,
            "finished_at": None,
            "result": None,
            "error": None,
        }
        _prune_old_jobs_locked()

    def _run() -> None:
        with _lock:
            if job_id in _jobs:
                _jobs[job_id]["status"] = "running"

        try:
            output = worker_fn(*args, **kwargs)
            payload = output.model_dump() if hasattr(output, "model_dump") else output
            with _lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "done"
                    _jobs[job_id]["result"] = payload
                    _jobs[job_id]["finished_at"] = _utc_now_iso()
        except Exception as exc:
            detail = getattr(exc, "detail", str(exc))
            with _lock:
                if job_id in _jobs:
                    _jobs[job_id]["status"] = "failed"
                    _jobs[job_id]["error"] = str(detail)
                    _jobs[job_id]["finished_at"] = _utc_now_iso()

    _executor.submit(_run)
    return {"job_id": job_id, "status": "queued", "created_at": created_at}


def get_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None
