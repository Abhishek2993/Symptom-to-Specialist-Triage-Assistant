"""Provenance recorded with every trained model and every report.

A number in a report is only useful if it can be traced to the exact code, data, config and
library versions that produced it.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from importlib import metadata
from pathlib import Path

from triage.paths import REPO_ROOT

_PACKAGES = ("numpy", "lightgbm", "pydantic", "matplotlib")


def git_state() -> dict[str, str | bool]:
    def run(*args: str) -> str:
        result = subprocess.run(  # noqa: S603 - fixed arguments, no shell
            ["git", *args],  # noqa: S607
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""

    commit = run("rev-parse", "HEAD") or "unknown"
    dirty = bool(run("status", "--porcelain", "--untracked-files=no"))
    return {"commit": commit, "dirty": dirty}


def file_sha256(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(*, config_sha256: str, data_lock: Path | None, synthetic: bool) -> dict[str, object]:
    versions = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:  # pragma: no cover
            versions[package] = "not installed"
    return {
        "git": git_state(),
        "config_sha256": config_sha256,
        "data_lock_sha256": file_sha256(data_lock),
        "synthetic_data": synthetic,
        "python": platform.python_version(),
        "packages": versions,
    }
