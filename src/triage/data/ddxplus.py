"""Typed access to the DDXPlus dataset (English release).

Reference: Fansi Tchango et al., "DDXPlus: A New Dataset For Automatic Medical Diagnosis",
NeurIPS 2022 Datasets & Benchmarks. Licence: CC-BY 4.0.

Format notes (from the official README):

* ``release_evidences.json`` - mapping ``name -> evidence definition``. An evidence is a
  symptom or an antecedent, and is Binary (``B``), Categorical (``C``) or Multi-choice (``M``).
  Evidences sharing a ``code_question`` form a group; the evidence whose ``name`` equals the
  ``code_question`` is the parent that must be positive before the others are asked.
* ``release_conditions.json`` - mapping ``name -> pathology``. ``severity`` is 1..5 and
  *lower means more severe*. Severity is a property of the pathology, not of the patient.
* ``release_{train,validate,test}_patients.zip`` - one CSV each. List-valued columns are
  Python literal strings. Evidence tokens are ``E_x`` (binary) or ``E_x_@_V`` (categorical /
  multi-choice), where ``V`` is a value code (``V_123``) or an integer on a scale.

Patients are loaded lazily (``iter_patients``) because the train split has ~1M rows.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import re
import zipfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, field_validator

EVIDENCE_VALUE_SEPARATOR = "_@_"
Split = Literal["train", "validate", "test"]
SPLITS: tuple[Split, ...] = ("train", "validate", "test")

EVIDENCES_FILE = "release_evidences.json"
CONDITIONS_FILE = "release_conditions.json"

_INT_RE = re.compile(r"-?\d+")
_DIFFERENTIAL_SUM_TOLERANCE = 1e-3

# A value attached to a categorical / multi-choice evidence: a code such as "V_161", or an
# integer on an ordinal scale (e.g. pain intensity 0-10).
EvidenceValue = str | int


class DataType(StrEnum):
    BINARY = "B"
    CATEGORICAL = "C"
    MULTI_CHOICE = "M"


class DDXPlusFormatError(ValueError):
    """Raised when a file does not follow the documented DDXPlus format."""


# --------------------------------------------------------------------------- definitions


class EvidenceDef(BaseModel):
    """One question/evidence from ``release_evidences.json``."""

    model_config = ConfigDict(frozen=True, populate_by_name=True, extra="ignore")

    name: str
    code_question: str
    question_en: str
    question_fr: str = ""
    is_antecedent: bool
    data_type: DataType
    default_value: EvidenceValue | float
    possible_values: tuple[EvidenceValue, ...] = Field(default=(), alias="possible-values")
    value_meaning: dict[str, dict[str, str]] = Field(default_factory=dict)

    @property
    def is_group_root(self) -> bool:
        """True if this evidence gates the other members of its question group."""
        return self.name == self.code_question

    def meaning_en(self, value: EvidenceValue) -> str:
        """Human-readable English meaning of a value (falls back to the raw value)."""
        entry = self.value_meaning.get(str(value))
        return entry.get("en", str(value)) if entry else str(value)


class ConditionDef(BaseModel):
    """One pathology from ``release_conditions.json``."""

    model_config = ConfigDict(frozen=True, populate_by_name=True, extra="ignore")

    condition_name: str
    name_en: str = Field(alias="cond-name-eng")
    name_fr: str = Field(default="", alias="cond-name-fr")
    icd10_id: str = Field(alias="icd10-id")
    severity: int = Field(ge=1, le=5, description="1 = most severe, 5 = least severe")
    symptoms: frozenset[str]
    antecedents: frozenset[str]

    @field_validator("symptoms", "antecedents", mode="before")
    @classmethod
    def _keys_of_mapping(cls, value: object) -> object:
        # Stored upstream as {"E_65": {}, ...}; only the keys carry information.
        return frozenset(value) if isinstance(value, dict) else value


# --------------------------------------------------------------------------- patients


@dataclass(frozen=True, slots=True)
class Evidence:
    """An evidence observed in a patient; ``value`` is ``None`` for binary evidences."""

    name: str
    value: EvidenceValue | None = None


@dataclass(frozen=True, slots=True)
class Patient:
    age: int
    sex: Literal["M", "F"]
    pathology: str
    evidences: tuple[Evidence, ...]
    initial_evidence: str
    differential: tuple[tuple[str, float], ...]

    @property
    def evidence_names(self) -> frozenset[str]:
        return frozenset(e.name for e in self.evidences)


def parse_evidence_token(token: str) -> Evidence:
    """Parse ``"E_48"`` / ``"E_54_@_V_161"`` / ``"E_56_@_4"`` into an :class:`Evidence`."""
    name, sep, raw = token.partition(EVIDENCE_VALUE_SEPARATOR)
    if not name:
        raise DDXPlusFormatError(f"Empty evidence name in token {token!r}")
    if not sep:
        return Evidence(name=name)
    if not raw:
        raise DDXPlusFormatError(f"Missing value after separator in token {token!r}")
    value: EvidenceValue = int(raw) if _INT_RE.fullmatch(raw) else raw
    return Evidence(name=name, value=value)


def _literal(text: str, column: str) -> object:
    # ast.literal_eval only evaluates Python literals; it cannot execute code, which matters
    # because dataset files are treated as untrusted input.
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        raise DDXPlusFormatError(f"Column {column}: not a Python literal: {text[:80]!r}") from exc


def parse_patient_row(row: dict[str, str]) -> Patient:
    """Convert one raw CSV row into a :class:`Patient`."""
    try:
        sex = row["SEX"].strip()
        if sex not in ("M", "F"):
            raise DDXPlusFormatError(f"Unexpected SEX value {sex!r}")
        evidence_tokens = _literal(row["EVIDENCES"], "EVIDENCES")
        differential_raw = _literal(row["DIFFERENTIAL_DIAGNOSIS"], "DIFFERENTIAL_DIAGNOSIS")
        if not isinstance(evidence_tokens, list) or not isinstance(differential_raw, list):
            raise DDXPlusFormatError("EVIDENCES and DIFFERENTIAL_DIAGNOSIS must be lists")
        differential = tuple((str(name), float(prob)) for name, prob in differential_raw)
        return Patient(
            age=int(row["AGE"]),
            sex=sex,  # type: ignore[arg-type]  # narrowed by the membership check above
            pathology=row["PATHOLOGY"].strip(),
            evidences=tuple(parse_evidence_token(str(t)) for t in evidence_tokens),
            initial_evidence=row["INITIAL_EVIDENCE"].strip(),
            differential=differential,
        )
    except KeyError as exc:
        raise DDXPlusFormatError(f"Missing column {exc}") from exc


@contextmanager
def _open_patient_csv(path: Path) -> Iterator[TextIO]:
    """Open a patients file, transparently reading the single member of a ``.zip``."""
    with ExitStack() as stack:
        if path.suffix == ".zip":
            archive = stack.enter_context(zipfile.ZipFile(path))
            members = [m for m in archive.namelist() if not m.endswith("/")]
            if len(members) != 1:
                raise DDXPlusFormatError(f"{path.name}: expected one member, got {members}")
            # Streaming the member never writes to disk, so untrusted archive member
            # names cannot cause path traversal.
            binary = stack.enter_context(archive.open(members[0]))
            yield stack.enter_context(io.TextIOWrapper(binary, encoding="utf-8", newline=""))
        else:
            yield stack.enter_context(path.open(encoding="utf-8", newline=""))


def iter_patients(path: Path, limit: int | None = None) -> Iterator[Patient]:
    """Stream patients from a ``.csv`` or single-member ``.zip`` file."""
    with _open_patient_csv(path) as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if limit is not None and index >= limit:
                return
            yield parse_patient_row(row)


# --------------------------------------------------------------------------- release


def load_evidences(path: Path) -> dict[str, EvidenceDef]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DDXPlusFormatError(f"{path.name}: top level must be an object")
    evidences = {key: EvidenceDef.model_validate(value) for key, value in raw.items()}
    for key, evidence in evidences.items():
        if key != evidence.name:
            raise DDXPlusFormatError(f"{path.name}: key {key!r} != name {evidence.name!r}")
    return evidences


def load_conditions(path: Path) -> dict[str, ConditionDef]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise DDXPlusFormatError(f"{path.name}: top level must be an object")
    conditions = {key: ConditionDef.model_validate(value) for key, value in raw.items()}
    for key, condition in conditions.items():
        if key != condition.condition_name:
            raise DDXPlusFormatError(
                f"{path.name}: key {key!r} != condition_name {condition.condition_name!r}"
            )
    return conditions


@dataclass(frozen=True)
class DDXPlusRelease:
    """The definitions of a DDXPlus release plus the location of its patient splits."""

    root: Path
    evidences: dict[str, EvidenceDef]
    conditions: dict[str, ConditionDef]

    @classmethod
    def from_dir(cls, root: Path) -> DDXPlusRelease:
        return cls(
            root=root,
            evidences=load_evidences(root / EVIDENCES_FILE),
            conditions=load_conditions(root / CONDITIONS_FILE),
        )

    def split_path(self, split: Split) -> Path:
        for suffix in (".zip", ".csv"):
            candidate = self.root / f"release_{split}_patients{suffix}"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No file for split {split!r} in {self.root}")

    def patients(self, split: Split, limit: int | None = None) -> Iterator[Patient]:
        return iter_patients(self.split_path(split), limit=limit)

    # ------------------------------------------------------------------ question structure

    def orphan_questions(self) -> dict[str, str]:
        """Evidences whose ``code_question`` parent is missing from the release.

        The public English release has five such antecedents (e.g. E_69 "Do you have
        diabetes?" -> E_68). Their parents were evidently dropped upstream. They are treated as
        top-level questions (see :meth:`parent_of`).
        """
        return {
            e.name: e.code_question
            for e in self.evidences.values()
            if e.code_question not in self.evidences
        }

    def parent_of(self, name: str) -> str:
        """The question that gates ``name``; itself for top-level and orphaned questions."""
        parent = self.evidences[name].code_question
        return parent if parent in self.evidences else name

    # ------------------------------------------------------------------ validation

    def validate_definitions(self) -> list[str]:
        """Cross-reference checks between evidence and condition definitions.

        Orphaned questions (missing parent) are not reported here; they are a known upstream
        property of the release, listed by :meth:`orphan_questions` and pinned in a test.
        """
        issues: list[str] = []
        for evidence in self.evidences.values():
            if evidence.data_type is not DataType.BINARY and not evidence.possible_values:
                issues.append(f"{evidence.name}: non-binary evidence without possible values")
        for condition in self.conditions.values():
            for ref in condition.symptoms | condition.antecedents:
                if ref not in self.evidences:
                    issues.append(f"{condition.condition_name}: unknown evidence {ref}")
        return issues

    def validate_patient(self, patient: Patient) -> list[str]:
        """Return a list of format/consistency problems (empty list = valid)."""
        issues: list[str] = []
        if patient.pathology not in self.conditions:
            issues.append(f"unknown pathology {patient.pathology!r}")
        if patient.age < 0:
            issues.append(f"negative age {patient.age}")

        categorical_seen: set[str] = set()
        for evidence in patient.evidences:
            definition = self.evidences.get(evidence.name)
            if definition is None:
                issues.append(f"unknown evidence {evidence.name!r}")
                continue
            if definition.data_type is DataType.BINARY:
                if evidence.value is not None:
                    issues.append(f"binary evidence {evidence.name} carries a value")
                continue
            if evidence.value is None:
                issues.append(f"{definition.data_type.name} evidence {evidence.name} lacks value")
            elif evidence.value not in definition.possible_values:
                issues.append(f"{evidence.name}: value {evidence.value!r} not allowed")
            if definition.data_type is DataType.CATEGORICAL:
                if evidence.name in categorical_seen:
                    issues.append(f"categorical evidence {evidence.name} repeated")
                categorical_seen.add(evidence.name)

        if patient.initial_evidence not in patient.evidence_names:
            issues.append(f"initial evidence {patient.initial_evidence!r} not in evidences")

        total = 0.0
        for name, probability in patient.differential:
            total += probability
            if name not in self.conditions:
                issues.append(f"unknown pathology in differential {name!r}")
            if not 0.0 <= probability <= 1.0:
                issues.append(f"differential probability out of range for {name!r}")
        if patient.differential and abs(total - 1.0) > _DIFFERENTIAL_SUM_TOLERANCE:
            issues.append(f"differential probabilities sum to {total:.4f}")
        return issues
