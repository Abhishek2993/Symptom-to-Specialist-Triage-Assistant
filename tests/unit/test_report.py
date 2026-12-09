from __future__ import annotations

from pathlib import Path

import pytest

from triage.data.ddxplus import DDXPlusRelease
from triage.data.report import age_band, compute_split_stats, main, render_markdown


@pytest.mark.parametrize(
    ("age", "band"),
    [(0, "<1"), (4, "1-4"), (17, "5-17"), (18, "18-39"), (64, "40-64"), (65, "65+")],
)
def test_age_band(age: int, band: str) -> None:
    assert age_band(age) == band


def test_compute_split_stats(mini_release: DDXPlusRelease) -> None:
    stats = compute_split_stats("train", mini_release.patients("train"), mini_release)
    assert stats.n_patients == 5
    assert stats.n_invalid == 0
    assert stats.pathology["URTI"] == 3
    assert stats.pathology_adult["URTI"] == 2  # one URTI patient is 3 years old
    assert stats.severity[5] == 3
    assert stats.pathology_in_differential == 5
    assert stats.sex == {"M": 2, "F": 3}


def test_render_markdown_contains_key_sections(mini_release: DDXPlusRelease) -> None:
    stats = [compute_split_stats("test", mini_release.patients("test"), mini_release)]
    text = render_markdown(mini_release, stats)
    assert "| test | 5 | 0 |" in text
    assert "| Pulmonary embolism | I26.9 | 2 | 1 |" in text
    assert "Sample issues" not in text


def test_cli_writes_report(mini_release_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "reports" / "stats.md"
    assert main(["--data-dir", str(mini_release_dir), "--out", str(out)]) == 0
    assert out.read_text().startswith("# DDXPlus")
