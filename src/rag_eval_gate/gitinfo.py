import subprocess
from pathlib import Path


def git_state(root=None):
    cwd = str(Path(root)) if root else None
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, timeout=5
        )
    except OSError:
        return "unknown", True
    if head.returncode != 0 or status.returncode != 0:
        return "unknown", True
    commit = head.stdout.strip() or "unknown"
    dirty = bool(status.stdout.strip())
    return commit, dirty
