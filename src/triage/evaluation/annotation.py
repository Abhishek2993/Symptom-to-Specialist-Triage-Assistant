"""Score the blind faithfulness annotation against the automatic NLI check.

Usage::

    python -m triage.evaluation.annotation eval/reports/phase5/annotation
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LABELS = ("supported", "partial", "unsupported")


@dataclass(frozen=True)
class AnnotationScore:
    n: int
    counts: dict[str, int]
    human_supported: float  # share labelled "supported"
    nli_supported: float  # share the NLI check accepts, same sentences
    agreement: float  # human "supported" vs NLI accepted
    kappa: float | None  # Cohen's kappa for that binary agreement


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    n = len(a)
    if n == 0 or len(b) != n:
        return None
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def score(directory: Path, threshold: float = 0.5) -> AnnotationScore:
    key = json.loads((directory / "key.json").read_text(encoding="utf-8"))
    human: list[str] = []
    nli: list[bool] = []
    with (directory / "sheet.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = row["label"].strip().lower()
            if not label:
                continue
            if label not in LABELS:
                raise ValueError(f"{row['id']}: label must be one of {LABELS}, got {label!r}")
            human.append(label)
            nli.append(float(key[row["id"]]["entailment"]) >= threshold)
    if not human:
        raise ValueError("no labelled rows yet")
    supported = [h == "supported" for h in human]
    n = len(human)
    return AnnotationScore(
        n=n,
        counts=dict(Counter(human)),
        human_supported=sum(supported) / n,
        nli_supported=sum(nli) / n,
        agreement=sum(x == y for x, y in zip(supported, nli, strict=True)) / n,
        kappa=cohen_kappa(supported, nli),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)
    result = score(args.directory, args.threshold)
    kappa = "n/a" if result.kappa is None else f"{result.kappa:.2f}"
    print(f"{result.n} labelled sentences: {result.counts}")
    print(
        f"human 'supported': {result.human_supported:.1%}; NLI accepts: {result.nli_supported:.1%}"
    )
    print(f"agreement: {result.agreement:.1%}; Cohen's kappa: {kappa}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
