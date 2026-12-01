import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src" / "rag_eval_gate"
BANNED_PREFIXES = ("langchain", "llama_index", "sqlalchemy", "sqlmodel", "peewee", "tortoise", "django")
ALLOWED_SINGLE_BASES = {"BaseModel", "Exception", "Protocol"}


def _py_files():
    return sorted(SRC_DIR.rglob("*.py"))


def test_file_line_limits():
    for path in _py_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 250, (
            f"{path.name} 有 {len(lines)} 行 (>250)。请按职责拆出子模块以保持初学者可读性。"
        )


def test_function_line_limits():
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = node.end_lineno - node.lineno + 1
                assert length <= 55, (
                    f"{path.name}:{node.name} 有 {length} 行 (>55)。请拆分为更小的单一职责辅助函数。"
                )


def test_no_async_or_metaclass():
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.AsyncFunctionDef), (
                f"{path.name}:{node.name} 使用了 async def；请改为同步 def 以防阻塞 SQLite 与事件循环。"
            )
            if isinstance(node, ast.ClassDef):
                for kw in node.keywords:
                    assert kw.arg != "metaclass", (
                        f"{path.name}:{node.name} 禁止使用 metaclass；请改用显式函数或简单数据类。"
                    )


def test_single_inheritance_no_internal_subclass():
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        local_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        all_internal = local_classes
        for other in _py_files():
            t = ast.parse(other.read_text(encoding="utf-8"), str(other))
            all_internal |= {n.name for n in ast.walk(t) if isinstance(n, ast.ClassDef)}
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                assert len(node.bases) <= 1, (
                    f"{path.name}:{node.name} 存在多继承；请限制为单基类或组合。"
                )
                for base in node.bases:
                    base_name = getattr(base, "id", getattr(base, "attr", ""))
                    assert base_name not in all_internal, (
                        f"{path.name}:{node.name} 继承了包内类 {base_name}；请改用组合或 Protocol。"
                    )
                    assert base_name in ALLOWED_SINGLE_BASES, (
                        f"{path.name}:{node.name} 基类 {base_name} 不在允许清单 {ALLOWED_SINGLE_BASES}。"
                    )


def test_no_heavy_blackbox_frameworks():
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(BANNED_PREFIXES), (
                        f"{path.name} 禁止导入黑盒框架 {alias.name}；请使用直白轻量实现。"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(BANNED_PREFIXES), (
                    f"{path.name} 禁止从黑盒框架 {node.module} 导入；请使用直白轻量实现。"
                )


def test_text_writes_force_lf():
    for folder in (SRC_DIR, ROOT / "scripts"):
        for path in sorted(folder.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write_text":
                    nl = next((kw.value for kw in node.keywords if kw.arg == "newline"), None)
                    assert isinstance(nl, ast.Constant) and nl.value == "\n", (
                        f"{path.name}:{node.lineno} 调用 write_text 必须显式传 newline='\\n'，防止 Windows 写 CRLF。"
                    )


def test_gitattributes_enforces_lf():
    attrs = ROOT / ".gitattributes"
    assert attrs.exists(), "缺少 .gitattributes，Windows 默认 core.autocrlf=true 检出会破坏哈希锁。"
    if shutil.which("git") and (ROOT / ".git").exists():
        targets = [
            "data/eval/bench_200.json", "data/baselines/hybrid_rerank.json",
            "tests/fixtures/mini_bench.json", "policies/default.yaml",
        ]
        res = subprocess.run(["git", "check-attr", "eol", "--", *targets],
                             cwd=ROOT, capture_output=True, text=True, check=True)
        for line in res.stdout.strip().splitlines():
            assert line.endswith(": lf"), f"{line} 未锁定 eol=lf，请检查 .gitattributes。"


def test_pythonpath_and_cp936_import():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'pythonpath = ["src"]' in pyproject, "pyproject.toml 需声明 pythonpath = [\"src\"] 防止非 UTF-8 路径漏加载。"
    env = {**os.environ, "PYTHONUTF8": "0"}
    res = subprocess.run([sys.executable, "-c", "import rag_eval_gate"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"关闭 PYTHONUTF8 时导入失败（疑似 .pth 含中文触发 Windows cp936 乱码）: {res.stderr}"
