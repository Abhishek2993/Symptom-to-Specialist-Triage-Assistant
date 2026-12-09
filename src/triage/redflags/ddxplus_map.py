"""Derive red-flag findings from DDXPlus answers (``knowledge/ddxplus_redflag_map.yaml``).

Works on encoded feature rows (``NaN`` = not asked), vectorised over patients, in the same
three-valued logic as the rules: a finding is TRUE, FALSE, or UNKNOWN (left out of the answers,
so it can still be asked). Value lists are written in English and resolved to DDXPlus codes when
loading, so a typo or a value that does not exist fails loudly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from triage.features.encoding import FeatureSpace
from triage.paths import KNOWLEDGE_DIR
from triage.redflags.logic import AnswerValue
from triage.redflags.vocabulary import FindingKind, Vocabulary

DEFAULT_MAP_PATH: Path = KNOWLEDGE_DIR / "ddxplus_redflag_map.yaml"

# Kleene truth values as small ints so that AND = min and OR = max, vectorised.
FALSE, UNKNOWN, TRUE = 0, 1, 2
Truth3 = npt.NDArray[np.int8]


class MappingError(ValueError):
    """The mapping file does not fit the release or the red-flag vocabulary."""


@dataclass(frozen=True)
class _Atom:
    columns: tuple[int, ...]  # feature columns of the evidence
    kind: str  # binary | multi | categorical | ordinal
    accept: frozenset[float]  # encoded values that make the atom TRUE (binary/multi/categorical)
    at_least: float | None = None  # ordinal threshold


@dataclass(frozen=True)
class _Node:
    op: str  # "all" | "any"
    children: tuple[_Atom | _Node, ...]


Expr = _Atom | _Node


def _atom(raw: Mapping[str, Any], space: FeatureSpace, where: str) -> _Atom:
    evidence = raw.get("evidence")
    if evidence not in space.definitions:
        raise MappingError(f"{where}: unknown evidence {evidence!r}")
    cols = tuple(space.columns_of(evidence))
    column = space.columns[cols[0]]
    extra = set(raw) - {"evidence"}
    if not extra:
        if column.kind != "binary":
            raise MappingError(f"{where}: {evidence} is {column.kind}; give any_of or at_least")
        return _Atom(cols, "binary", frozenset({1.0}))
    if extra == {"at_least"}:
        if column.kind != "ordinal":
            raise MappingError(f"{where}: at_least needs an ordinal evidence, {evidence} is not")
        return _Atom(cols, "ordinal", frozenset(), float(raw["at_least"]))
    if extra == {"any_of"}:
        if column.kind not in ("multi", "categorical"):
            raise MappingError(f"{where}: any_of needs a categorical or multi-choice evidence")
        definition = space.definitions[evidence]
        by_meaning: dict[str, list[str]] = {}
        for value in definition.possible_values:
            by_meaning.setdefault(definition.meaning_en(value), []).append(str(value))
        codes: list[str] = []
        for meaning in raw["any_of"]:
            matches = by_meaning.get(meaning, [])
            if len(matches) != 1:
                raise MappingError(
                    f"{where}: {evidence} has {len(matches)} values meaning {meaning!r}"
                )
            codes.append(matches[0])
        if column.kind == "multi":
            selected = tuple(c for c in cols if str(space.columns[c].value) in codes)
            return _Atom(selected, "multi", frozenset({1.0}))
        indices = {float(i) for i, v in enumerate(column.categories) if str(v) in codes}
        return _Atom(cols, "categorical", frozenset(indices))
    raise MappingError(f"{where}: unexpected keys {sorted(extra)}")


def _expr(raw: object, space: FeatureSpace, where: str) -> Expr:
    if not isinstance(raw, Mapping):
        raise MappingError(f"{where}: expected a mapping")
    if set(raw) in ({"all"}, {"any"}):
        op = next(iter(raw))
        items = raw[op]
        if not isinstance(items, list) or not items:
            raise MappingError(f"{where}.{op}: expected a non-empty list")
        return _Node(op, tuple(_expr(x, space, f"{where}.{op}[{i}]") for i, x in enumerate(items)))
    return _atom(raw, space, where)


def _evaluate(expr: Expr, rows: npt.NDArray[np.float32]) -> Truth3:
    if isinstance(expr, _Node):
        parts = [_evaluate(child, rows) for child in expr.children]
        combine = np.minimum if expr.op == "all" else np.maximum
        out = parts[0]
        for part in parts[1:]:
            out = combine(out, part)
        return out
    block = rows[:, list(expr.columns)]
    unknown = np.isnan(block).any(axis=1)
    if expr.kind == "ordinal":
        assert expr.at_least is not None  # noqa: S101
        hit = block[:, 0] >= expr.at_least
    elif expr.kind == "multi":
        hit = (block == 1.0).any(axis=1)
    else:
        hit = np.isin(block[:, 0], list(expr.accept))
    result = np.where(hit, TRUE, FALSE).astype(np.int8)
    result[unknown] = UNKNOWN
    return result


class RedFlagMap:
    def __init__(
        self, space: FeatureSpace, vocabulary: Vocabulary, path: Path = DEFAULT_MAP_PATH
    ) -> None:
        with path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        mapped: dict[str, Any] = raw.get("mapped") or {}
        unmapped: dict[str, str] = raw.get("unmapped") or {}
        both = set(mapped) & set(unmapped)
        if both:
            raise MappingError(f"findings both mapped and unmapped: {sorted(both)}")
        listed = set(mapped) | set(unmapped)
        missing = [f.id for f in vocabulary.findings if f.id not in listed]
        unknown = sorted(listed - {f.id for f in vocabulary.findings})
        if missing or unknown:
            raise MappingError(f"missing findings {missing}; unknown findings {unknown}")
        if any(not str(reason).strip() for reason in unmapped.values()):
            raise MappingError("every unmapped finding needs a reason")
        self.version: str = str(raw["version"])
        self.unmapped: dict[str, str] = dict(unmapped)
        self._boolean: dict[str, Expr] = {}
        self._scale: dict[str, int] = {}
        for finding_id, spec in mapped.items():
            finding = vocabulary[finding_id]
            if finding.kind is FindingKind.SCALE:
                source = spec.get("scale_from") if isinstance(spec, Mapping) else None
                if (
                    source not in space.definitions
                    or space.columns[space.columns_of(source)[0]].kind != "ordinal"
                ):
                    raise MappingError(
                        f"{finding_id}: scale findings need scale_from: <ordinal evidence>"
                    )
                self._scale[finding_id] = space.columns_of(source)[0]
            else:
                self._boolean[finding_id] = _expr(spec, space, finding_id)
        self._order = [f.id for f in vocabulary.findings]

    @property
    def mapped(self) -> tuple[str, ...]:
        return tuple(f for f in self._order if f in self._boolean or f in self._scale)

    def derive(self, rows: npt.NDArray[np.float32]) -> list[dict[str, AnswerValue]]:
        """Red-flag answers per row. UNKNOWN findings and unmapped findings are left out."""
        truths = {fid: _evaluate(expr, rows) for fid, expr in self._boolean.items()}
        out: list[dict[str, AnswerValue]] = []
        for r in range(rows.shape[0]):
            answers: dict[str, AnswerValue] = {}
            for fid in self._order:
                if fid in truths and truths[fid][r] != UNKNOWN:
                    answers[fid] = bool(truths[fid][r] == TRUE)
                elif fid in self._scale and not np.isnan(rows[r, self._scale[fid]]):
                    answers[fid] = int(rows[r, self._scale[fid]])
            out.append(answers)
        return out

    def complete_answers(self, rows: npt.NDArray[np.float32]) -> list[dict[str, AnswerValue]]:
        """For fully known records: mapped findings derived, unmapped findings answered "no".

        Used to let simulated patients answer the red-flag screening from their record.
        """
        if np.isnan(rows[:, 2:]).any():
            raise ValueError("complete_answers needs fully observed rows")
        derived = self.derive(rows)
        for answers in derived:
            for fid in self._order:
                answers.setdefault(fid, False)
        return derived


def merge(
    screening: Mapping[str, AnswerValue], derived: Mapping[str, AnswerValue]
) -> dict[str, AnswerValue]:
    """Combine screening answers with findings derived from later questionnaire answers.

    Escalation only: a finding becomes "yes" if either source says yes; a scale takes the
    maximum. A later "no" never overrides an earlier "yes" or "not sure".
    """
    merged: dict[str, AnswerValue] = dict(screening)
    for fid, value in derived.items():
        current = merged.get(fid)
        if current is None:
            merged[fid] = value
        elif value is True:
            merged[fid] = True
        elif (
            isinstance(value, int)
            and not isinstance(value, bool)
            and isinstance(current, int)
            and not isinstance(current, bool)
        ):
            merged[fid] = max(current, value)
    return merged
