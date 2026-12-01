from fastapi import Query, Request

from .api_console import check_console_csrf
from .api_models import EvalJobCreate
from .diagnosis import get_run_item_detail, list_run_items, replay_run_item
from .eval_board import build_run_list, get_run_report, verify_run_bundle
from .jobs import start_eval_job


def register_eval_routes(app, settings, bench_mgr, job_store):
    @app.get("/api/v1/eval/runs")
    def list_runs(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return build_run_list(settings.db, limit=limit, offset=offset)

    @app.get("/api/v1/eval/runs/{run_id}/report")
    def read_run_report(run_id: str):
        return get_run_report(settings.db, run_id)

    @app.post("/api/v1/eval/runs/{run_id}/verify")
    def verify_run(run_id: str):
        return verify_run_bundle(settings.db, run_id)

    @app.get("/api/v1/eval/runs/{run_id}/items")
    def list_diagnosis_items(run_id: str, failure_type: str | None = None, category: str | None = None,
                             only_failed: bool = True, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return list_run_items(settings, run_id, failure_type=failure_type, category=category,
                              only_failed=only_failed, limit=limit, offset=offset)

    @app.get("/api/v1/eval/runs/{run_id}/items/{qid}")
    def read_diagnosis_item(run_id: str, qid: str):
        return get_run_item_detail(settings, run_id, qid)

    @app.post("/api/v1/eval/runs/{run_id}/items/{qid}/replay")
    def replay_diagnosis_item(run_id: str, qid: str):
        return replay_run_item(settings, bench_mgr, run_id, qid)

    @app.post("/api/v1/eval/jobs", status_code=202)
    def create_eval_job(request: Request, body: EvalJobCreate = EvalJobCreate()):
        check_console_csrf(request)
        return start_eval_job(settings, bench_mgr, job_store, strategy=body.strategy, top_k=body.top_k)

    @app.get("/api/v1/eval/jobs/{job_id}")
    def read_eval_job(job_id: str):
        return job_store.get(job_id)

    @app.post("/api/v1/eval/jobs/{job_id}/cancel", status_code=202)
    def cancel_eval_job(request: Request, job_id: str):
        check_console_csrf(request)
        return job_store.request_cancel(job_id)
