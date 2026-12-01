import threading
import uuid
from datetime import datetime, timezone

from .config import ServiceError
from .evaluator import run_eval


class JobCancelled(Exception):
    pass


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JobStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._jobs = {}
        self._events = {}
        self._order = []

    def create(self, strategy, top_k):
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        job = {
            "job_id": job_id, "state": "running", "strategy": strategy, "top_k": top_k,
            "done": 0, "total": 0, "started_at": _now_iso(), "finished_at": None,
            "run_id": None, "decision": None, "error_code": None,
        }
        ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._events[job_id] = ev
            self._order.append(job_id)
            while len(self._order) > 20:
                old = self._order.pop(0)
                self._jobs.pop(old, None)
                self._events.pop(old, None)
        return dict(job), ev

    def update(self, job_id, **fields):
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ServiceError(404, "job_missing", "评测任务不存在")
            return dict(job)

    def latest(self):
        with self._lock:
            if not self._order:
                return None
            last = self._jobs.get(self._order[-1])
            return dict(last) if last else None

    def request_cancel(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ServiceError(404, "job_missing", "评测任务不存在")
            if job["state"] in ("succeeded", "failed", "cancelled"):
                raise ServiceError(409, "job_finished", "评测任务已结束，无法取消")
            job["state"] = "cancelling"
            self._events[job_id].set()
            return dict(job)


def _run_worker(settings, mgr, store, job_id, ev, strategy, top_k, cache):
    def on_item(done, total):
        store.update(job_id, done=done, total=total)
        if ev.is_set():
            raise JobCancelled()

    try:
        out = run_eval(settings, strategy, top_k, policy_path="policies/default.yaml",
                       out_dir="dist/web", cache=cache, on_item=on_item)
        store.update(job_id, state="succeeded", finished_at=_now_iso(),
                     run_id=out["run_id"], decision=out["decision"]["decision"])
    except JobCancelled:
        store.update(job_id, state="cancelled", finished_at=_now_iso())
    except Exception as exc:
        store.update(job_id, state="failed", finished_at=_now_iso(),
                     error_code=getattr(exc, "code", "eval_failed"))
    finally:
        mgr.eval_lock.release()


def start_eval_job(settings, mgr, store, strategy="bm25", top_k=5):
    cache = mgr.get_index()
    if not mgr.eval_lock.acquire(blocking=False):
        raise ServiceError(409, "eval_busy", "已有评测任务正在运行")
    try:
        job, ev = store.create(strategy, top_k)
        thread = threading.Thread(
            target=_run_worker,
            args=(settings, mgr, store, job["job_id"], ev, strategy, top_k, cache),
            daemon=True,
        )
        thread.start()
        return job
    except Exception:
        mgr.eval_lock.release()
        raise
