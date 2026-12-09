from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

import pytest

from triage.data.ddxplus import DDXPlusRelease
from triage.paths import DEFAULT_DDXPLUS_DIR
from triage.redflags.rules import RuleSet, load_ruleset

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "ddxplus_mini"


@pytest.fixture
def mini_release_dir(tmp_path: Path) -> Path:
    """A synthetic DDXPlus-format release with all three splits zipped like upstream."""
    root = tmp_path / "ddxplus"
    root.mkdir()
    for name in ("release_evidences.json", "release_conditions.json"):
        shutil.copy(FIXTURE_DIR / name, root / name)
    csv_bytes = (FIXTURE_DIR / "patients.csv").read_bytes()
    for split in ("train", "validate", "test"):
        with zipfile.ZipFile(root / f"release_{split}_patients.zip", "w") as archive:
            # Upstream archives contain a single member without a file extension.
            archive.writestr(f"release_{split}_patients", csv_bytes)
    return root


@pytest.fixture
def mini_release(mini_release_dir: Path) -> DDXPlusRelease:
    return DDXPlusRelease.from_dir(mini_release_dir)


@pytest.fixture(scope="session")
def ruleset() -> RuleSet:
    return load_ruleset()


@pytest.fixture
def real_ddxplus_dir() -> Path:
    """The real release, if downloaded. Tests using this are skipped otherwise."""
    root = Path(os.environ.get("DDXPLUS_DIR", DEFAULT_DDXPLUS_DIR))
    if not (root / "release_conditions.json").exists():
        pytest.skip(f"real DDXPlus release not found in {root} (run `make data`)")
    return root
