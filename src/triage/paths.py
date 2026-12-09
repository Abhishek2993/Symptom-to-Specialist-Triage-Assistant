"""Well-known repository paths.

Rules and knowledge files live at the repository root (not inside the package) on purpose:
they are versioned, human-reviewed artefacts that a clinician should be able to read
without navigating source code.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR: Path = REPO_ROOT / "knowledge"
RULES_DIR: Path = REPO_ROOT / "rules"
MANIFESTS_DIR: Path = REPO_ROOT / "manifests"
DEFAULT_DDXPLUS_DIR: Path = REPO_ROOT / "data" / "raw" / "ddxplus"
