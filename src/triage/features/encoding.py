"""Tri-state feature encoding: yes / no / *not asked*.

A DDXPlus record is complete: every evidence not listed is implicitly "no" (or its default
value). A questionnaire, however, observes only the questions it asked. A model trained on
complete records and fed "not asked" as "no" would be badly miscalibrated in deployment
(docs/PLAN.md, weakness 5). So every column is ``NaN`` when its question was not asked, and
models are trained on randomly *masked* records that resemble partially answered
questionnaires.

Columns
-------
* ``age`` (years) and ``sex`` (1 = male): always known.
* binary evidence: 1 / 0 / NaN.
* ordinal categorical evidence (integer scale, e.g. pain 0-10): the value / NaN.
* coded categorical evidence (e.g. ``V_10``): index into ``possible_values`` / NaN
  (declared categorical for LightGBM).
* multi-choice evidence: one 0/1 column per possible value / NaN.

Question structure
------------------
Each evidence's ``code_question`` points at its parent. A child (e.g. "where is the pain?") is
only asked when its parent is answered positively. If the parent is answered "no", the child is
known to be at its default. If the parent is not asked, the child is unknown. Questions whose
parent is missing from the release are treated as top-level (``DDXPlusRelease.parent_of``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from triage.data.ddxplus import DataType, DDXPlusRelease, EvidenceDef, EvidenceValue, Patient

ColumnKind = Literal["age", "sex", "binary", "ordinal", "categorical", "multi"]
FloatMatrix = npt.NDArray[np.float32]
BoolMatrix = npt.NDArray[np.bool_]
IntVector = npt.NDArray[np.int64]

# An answer as the questionnaire records it. Absent key = not asked.
ObservedValue = bool | EvidenceValue | frozenset[EvidenceValue]
Observed = Mapping[str, ObservedValue]


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    kind: ColumnKind
    evidence: str | None = None
    value: EvidenceValue | None = None  # multi-choice: the value this column represents
    categories: tuple[EvidenceValue, ...] = ()  # ordinal / categorical: possible values


def _as_value(raw: EvidenceValue | float) -> EvidenceValue:
    if isinstance(raw, float):
        if not raw.is_integer():
            raise ValueError(f"non-integer default value {raw!r}")
        return int(raw)
    return raw


def _is_ordinal(definition: EvidenceDef) -> bool:
    return all(isinstance(v, int) for v in definition.possible_values)


class FeatureSpace:
    """Column layout derived from a release's evidence definitions (deterministic order)."""

    def __init__(self, release: DDXPlusRelease) -> None:
        self.evidences: tuple[str, ...] = tuple(sorted(release.evidences, key=_evidence_sort_key))
        self.definitions: dict[str, EvidenceDef] = dict(release.evidences)
        self.classes: tuple[str, ...] = tuple(sorted(release.conditions))
        self.class_index: dict[str, int] = {c: i for i, c in enumerate(self.classes)}

        columns: list[Column] = [Column("age", "age"), Column("sex", "sex")]
        self._columns_of: dict[str, list[int]] = {}
        for name in self.evidences:
            definition = self.definitions[name]
            start = len(columns)
            if definition.data_type is DataType.BINARY:
                columns.append(Column(name, "binary", name))
            elif definition.data_type is DataType.CATEGORICAL:
                kind: ColumnKind = "ordinal" if _is_ordinal(definition) else "categorical"
                columns.append(Column(name, kind, name, categories=definition.possible_values))
            else:
                for value in definition.possible_values:
                    columns.append(Column(f"{name}@{value}", "multi", name, value=value))
            self._columns_of[name] = list(range(start, len(columns)))
        self.columns: tuple[Column, ...] = tuple(columns)
        self.evidence_index: dict[str, int] = {e: i for i, e in enumerate(self.evidences)}
        # Column -> index of the evidence it belongs to (-1 for age / sex).
        self.column_evidence: IntVector = np.array(
            [self.evidence_index[c.evidence] if c.evidence else -1 for c in self.columns],
            dtype=np.int64,
        )
        self.parent: IntVector = np.array(
            [self.evidence_index[release.parent_of(e)] for e in self.evidences],
            dtype=np.int64,
        )
        self.topological_order: tuple[int, ...] = self._topological_order()
        self.default_row: FloatMatrix = self._default_row()

    # ------------------------------------------------------------------ layout helpers

    @property
    def n_columns(self) -> int:
        return len(self.columns)

    @property
    def categorical_columns(self) -> list[int]:
        return [i for i, c in enumerate(self.columns) if c.kind == "categorical"]

    def columns_of(self, evidence: str) -> list[int]:
        return self._columns_of[evidence]

    def fingerprint(self) -> str:
        """Hash of the column layout; stored with trained models to catch mismatches."""
        payload = json.dumps(
            [asdict(c) for c in self.columns] + list(self.classes), default=str, sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def _topological_order(self) -> tuple[int, ...]:
        order: list[int] = []
        state = [0] * len(self.evidences)  # 0 new, 1 visiting, 2 done

        def visit(i: int) -> None:
            if state[i] == 2:
                return
            if state[i] == 1:
                raise ValueError(f"cycle in code_question at {self.evidences[i]}")
            state[i] = 1
            parent = int(self.parent[i])
            if parent != i:
                visit(parent)
            state[i] = 2
            order.append(i)

        for i in range(len(self.evidences)):
            visit(i)
        return tuple(order)

    def _default_row(self) -> FloatMatrix:
        row = np.full(self.n_columns, np.nan, dtype=np.float32)
        for name in self.evidences:
            definition = self.definitions[name]
            default = _as_value(definition.default_value)
            cols = self._columns_of[name]
            column = self.columns[cols[0]]
            if column.kind == "binary":
                row[cols[0]] = 0.0
            elif column.kind in ("ordinal", "categorical"):
                row[cols[0]] = self._scalar(column, default)
            else:
                for c in cols:
                    row[c] = 1.0 if self.columns[c].value == default else 0.0
        return row

    # ------------------------------------------------------------------ complete records

    def encode_patients(self, patients: Sequence[Patient]) -> FloatMatrix:
        """Complete (fully known) feature rows for DDXPlus patients."""
        matrix = np.tile(self.default_row, (len(patients), 1))
        for r, patient in enumerate(patients):
            matrix[r, 0] = patient.age
            matrix[r, 1] = 1.0 if patient.sex == "M" else 0.0
            cleared: set[str] = set()
            for evidence in patient.evidences:
                cols = self._columns_of[evidence.name]
                column = self.columns[cols[0]]
                if column.kind == "binary":
                    matrix[r, cols[0]] = 1.0
                elif column.kind == "multi":
                    if evidence.name not in cleared:  # replace the default selection
                        matrix[r, cols] = 0.0
                        cleared.add(evidence.name)
                    matrix[r, cols[self._value_index(evidence.name, evidence.value)]] = 1.0
                else:
                    matrix[r, cols[0]] = self._scalar(column, evidence.value)
        return matrix

    def _value_index(self, evidence: str, value: EvidenceValue | None) -> int:
        values = self.definitions[evidence].possible_values
        if value is None or value not in values:
            raise ValueError(f"{evidence}: value {value!r} not in possible values")
        return values.index(value)

    @staticmethod
    def _scalar(column: Column, value: object) -> float:
        """Encoded value of an ordinal (the number) or categorical (its index) answer."""
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"{column.name}: {value!r} is not an allowed value")
        if value not in column.categories:
            raise ValueError(f"{column.name}: {value!r} is not an allowed value")
        if column.kind == "ordinal":
            return float(value)
        return float(column.categories.index(value))

    def labels(self, patients: Iterable[Patient]) -> IntVector:
        return np.array([self.class_index[p.pathology] for p in patients], dtype=np.int64)

    # ------------------------------------------------------------------ partial knowledge

    def positive(self, complete: FloatMatrix) -> BoolMatrix:
        """Per evidence: is its answer positive (yes / non-default) in each complete row?"""
        out = np.zeros((complete.shape[0], len(self.evidences)), dtype=np.bool_)
        for e, name in enumerate(self.evidences):
            cols = self._columns_of[name]
            out[:, e] = np.any(complete[:, cols] != self.default_row[cols], axis=1)
        return out

    def sample_known(
        self,
        complete: FloatMatrix,
        keep_prob: npt.NDArray[np.float64],
        rng: np.random.Generator,
        always_known: BoolMatrix | None = None,
    ) -> BoolMatrix:
        """Sample which evidences a questionnaire would have answered.

        Each askable question is asked independently with the row's ``keep_prob``. A child is
        askable only if its parent is known and positive; a child of a parent answered "no"
        is known (at its default) without being asked. ``always_known`` forces questions to
        be asked (e.g. the patient's initial complaint and its ancestors).
        """
        n = complete.shape[0]
        positive = self.positive(complete)
        asked = rng.random((n, len(self.evidences))) < keep_prob[:, None]
        if always_known is not None:
            asked |= always_known
        known = np.zeros_like(asked)
        for e in self.topological_order:
            parent = int(self.parent[e])
            if parent == e:
                known[:, e] = asked[:, e]
            else:
                parent_known = known[:, parent]
                parent_positive = positive[:, parent]
                known[:, e] = parent_known & (~parent_positive | asked[:, e])
        return known

    def initial_known(self, patients: Sequence[Patient]) -> BoolMatrix:
        """The initial complaint of each patient, plus its ancestors, as known."""
        out = np.zeros((len(patients), len(self.evidences)), dtype=np.bool_)
        for r, patient in enumerate(patients):
            e = self.evidence_index[patient.initial_evidence]
            while True:
                out[r, e] = True
                parent = int(self.parent[e])
                if parent == e:
                    break
                e = parent
        return out

    def apply_known(self, complete: FloatMatrix, known: BoolMatrix) -> FloatMatrix:
        """Blank out (NaN) every column whose evidence is not known. Age/sex stay."""
        masked = complete.copy()
        evidence_cols = self.column_evidence >= 0
        unknown = ~known[:, self.column_evidence[evidence_cols]]
        block = masked[:, evidence_cols]
        block[unknown] = np.nan
        masked[:, evidence_cols] = block
        return masked

    # ------------------------------------------------------------------ live answers

    def encode_observed(self, age: int, sex: Literal["M", "F"], observed: Observed) -> FloatMatrix:
        """One row from questionnaire answers (absent = not asked). Used at inference."""
        row = np.full((1, self.n_columns), np.nan, dtype=np.float32)
        row[0, 0] = age
        row[0, 1] = 1.0 if sex == "M" else 0.0
        for name, value in observed.items():
            if name not in self._columns_of:
                raise KeyError(f"unknown evidence {name!r}")
            cols = self._columns_of[name]
            column = self.columns[cols[0]]
            if column.kind == "binary":
                if not isinstance(value, bool):
                    raise TypeError(f"{name}: expected bool, got {value!r}")
                row[0, cols[0]] = 1.0 if value else 0.0
            elif column.kind == "multi":
                if not isinstance(value, frozenset):
                    raise TypeError(f"{name}: expected a set of values, got {value!r}")
                allowed = set(self.definitions[name].possible_values)
                if not value <= allowed:
                    raise ValueError(f"{name}: values {sorted(map(str, value - allowed))} unknown")
                for c in cols:
                    row[0, c] = 1.0 if self.columns[c].value in value else 0.0
            else:
                row[0, cols[0]] = self._scalar(column, value)
        return row


def _evidence_sort_key(name: str) -> tuple[int, str]:
    """``E_9`` before ``E_10``; non-numeric names after, alphabetically."""
    head, _, tail = name.partition("_")
    return (int(tail), "") if head == "E" and tail.isdigit() else (1 << 30, name)
