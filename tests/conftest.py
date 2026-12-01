import pytest


@pytest.fixture(autouse=True)
def clear_llm_env(monkeypatch, request):
    if request.node.get_closest_marker("live") is not None:
        return
    for var in ("RAG_LLM_BASE_URL", "RAG_LLM_API_KEY", "RAG_LLM_MODEL"):
        monkeypatch.delenv(var, raising=False)


def pytest_collection_modifyitems(config, items):
    markexpr = (config.getoption("-m") or "").strip()
    run_live = "live" in markexpr and "not live" not in markexpr
    if run_live:
        return
    skip_live = pytest.mark.skip(reason="live 测试默认跳过，请使用 pytest -m live 运行")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip_live)
