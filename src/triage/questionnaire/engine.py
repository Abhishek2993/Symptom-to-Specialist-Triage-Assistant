"""Question selection by expected information gain (EIG) over the naive Bayes posterior.

State is a single encoded feature row (``NaN`` = not asked), exactly the input the models take,
so the questionnaire, the models and the red-flag map all read the same representation and the
server can stay stateless (ADR 0002): the client sends the row (or the answers that produce it).

For a question q with answer A and the current posterior p over conditions,

    EIG(q) = H(p) - E_{a ~ P(A | answers so far)} [ H(p | A = a) ]

computed under the naive Bayes likelihoods:

* yes/no and single-choice questions: exactly, vectorised over all candidates;
* multi-choice questions (e.g. "where is the pain?", 165 locations): by Monte Carlo, sampling a
  condition from p and then each location independently, as naive Bayes assumes.

The policy is greedy (one step ahead). It undervalues gateway questions such as "do you have
pain?", whose value lies mostly in the follow-ups they unlock. That is a known limitation of
myopic EIG, and the fixed-order and random baselines show what it buys.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import numpy.typing as npt

from triage.features.encoding import FeatureSpace
from triage.models.naive_bayes import NaiveBayes

FloatRow = npt.NDArray[np.float32]
Vector = npt.NDArray[np.float64]
_EPS = 1e-12


def entropy(p: Vector) -> float:
    q = p[p > 0]
    return float(-(q * np.log(q)).sum())


def _entropy_rows(p: npt.NDArray[np.float64]) -> Vector:
    safe = np.clip(p, _EPS, 1.0)
    result: Vector = -(p * np.log(safe)).sum(axis=-1)
    return result


# ---------------------------------------------------------------------- question structure


class QuestionSpace:
    """Which questions exist, which are askable, and how answers reveal columns."""

    def __init__(self, space: FeatureSpace) -> None:
        self.space = space
        self.evidences = space.evidences
        self._first_col = np.array([space.columns_of(e)[0] for e in self.evidences])
        self._children: dict[int, list[int]] = {}
        for i, parent in enumerate(space.parent):
            if int(parent) != i:
                self._children.setdefault(int(parent), []).append(i)

    def known(self, row: FloatRow) -> npt.NDArray[np.bool_]:
        result: npt.NDArray[np.bool_] = ~np.isnan(row[self._first_col])
        return result

    def is_positive(self, row: FloatRow, e: int) -> bool:
        cols = self.space.columns_of(self.evidences[e])
        return bool(np.any(row[cols] != self.space.default_row[cols]))

    def askable(self, row: FloatRow) -> list[int]:
        known = self.known(row)
        out = []
        for e in range(len(self.evidences)):
            if known[e]:
                continue
            parent = int(self.space.parent[e])
            if parent == e or (known[parent] and self.is_positive(row, parent)):
                out.append(e)
        return out

    def reveal(self, row: FloatRow, e: int, complete: FloatRow) -> FloatRow:
        """Answer question ``e`` from a complete record. A "no" also settles its follow-ups."""
        out = row.copy()
        pending = [e]
        while pending:
            i = pending.pop()
            cols = self.space.columns_of(self.evidences[i])
            out[cols] = complete[cols]
            if not self.is_positive(out, i):
                pending.extend(self._children.get(i, []))
        return out

    def start(self, complete: FloatRow, initial_evidence: str) -> FloatRow:
        """Age, sex and the chief complaint (with the questions above it) are known."""
        row = np.full_like(complete, np.nan)
        row[:2] = complete[:2]
        chain = [self.space.evidence_index[initial_evidence]]
        while int(self.space.parent[chain[-1]]) != chain[-1]:
            chain.append(int(self.space.parent[chain[-1]]))
        for e in reversed(chain):
            row = self.reveal(row, e, complete)
        return row


# ---------------------------------------------------------------------- EIG under naive Bayes


@dataclass(frozen=True)
class _Tables:
    binary_ids: npt.NDArray[np.int64]  # evidence indices
    binary_theta: npt.NDArray[np.float64]  # (n_binary, C): P(yes | condition)
    single: dict[int, npt.NDArray[np.float64]]  # evidence -> (C, V) P(level | condition)
    multi: dict[int, npt.NDArray[np.float64]]  # evidence -> (C, V) P(value selected | condition)


class InformationGain:
    def __init__(self, nb: NaiveBayes, questions: QuestionSpace, *, mc_samples: int = 32) -> None:
        self.nb = nb
        self.questions = questions
        self.mc_samples = mc_samples
        space = questions.space
        binary_ids, binary_theta = [], []
        single: dict[int, npt.NDArray[np.float64]] = {}
        multi: dict[int, npt.NDArray[np.float64]] = {}
        for e, name in enumerate(space.evidences):
            cols = space.columns_of(name)
            kind = space.columns[cols[0]].kind
            if kind == "binary":
                binary_ids.append(e)
                binary_theta.append(np.exp(nb.log_likelihood[cols[0]][:, 1]))
            elif kind == "multi":
                multi[e] = np.stack([np.exp(nb.log_likelihood[c][:, 1]) for c in cols], axis=1)
            else:
                single[e] = np.exp(nb.log_likelihood[cols[0]])
        self.tables = _Tables(
            np.array(binary_ids, dtype=np.int64),
            np.array(binary_theta),
            single,
            multi,
        )

    def posterior(self, row: FloatRow) -> Vector:
        result: Vector = np.exp(self.nb.predict_log_proba(row[None, :])[0])
        return result

    def gains(
        self, row: FloatRow, candidates: Sequence[int], rng: np.random.Generator
    ) -> dict[int, float]:
        """EIG (nats) for each candidate evidence index."""
        p = self.posterior(row)
        h = entropy(p)
        wanted = set(candidates)
        out: dict[int, float] = {}

        t = self.tables
        mask = np.isin(t.binary_ids, list(wanted))
        if mask.any():
            theta = t.binary_theta[mask]  # (Q, C)
            p_yes = theta @ p
            post_yes = theta * p / np.maximum(p_yes, _EPS)[:, None]
            post_no = (1 - theta) * p / np.maximum(1 - p_yes, _EPS)[:, None]
            expected = p_yes * _entropy_rows(post_yes) + (1 - p_yes) * _entropy_rows(post_no)
            for e, g in zip(t.binary_ids[mask], h - expected, strict=True):
                out[int(e)] = float(g)
        for e in wanted & set(t.single):
            table = t.single[e]  # (C, V)
            p_v = p @ table
            post = (p[:, None] * table) / np.maximum(p_v, _EPS)[None, :]
            out[e] = h - float((p_v * _entropy_rows(post.T)).sum())
        for e in wanted & set(t.multi):
            theta = np.clip(t.multi[e], _EPS, 1 - _EPS)  # (C, V)
            classes = rng.choice(len(p), size=self.mc_samples, p=p)
            draws = rng.random((self.mc_samples, theta.shape[1])) < theta[classes]
            log_post = (
                np.log(np.maximum(p, _EPS))[None, :]
                + draws @ np.log(theta).T
                + (~draws) @ np.log(1 - theta).T
            )
            log_post -= log_post.max(axis=1, keepdims=True)
            post = np.exp(log_post)
            post /= post.sum(axis=1, keepdims=True)
            out[e] = h - float(_entropy_rows(post).mean())
        return out


# ---------------------------------------------------------------------- policies


class Policy(Protocol):
    name: str

    def choose(
        self, row: FloatRow, askable: Sequence[int], rng: np.random.Generator
    ) -> tuple[int, float]:
        """Return (evidence index, score). ``askable`` is non-empty."""
        ...


@dataclass
class EIGPolicy:
    gain: InformationGain
    name: str = "information_gain"

    def choose(
        self, row: FloatRow, askable: Sequence[int], rng: np.random.Generator
    ) -> tuple[int, float]:
        scores = self.gain.gains(row, askable, rng)
        best = max(askable, key=lambda e: (scores[e], -e))  # deterministic tie-break
        return best, scores[best]


@dataclass
class RandomPolicy:
    name: str = "random"

    def choose(
        self, row: FloatRow, askable: Sequence[int], rng: np.random.Generator
    ) -> tuple[int, float]:
        return int(rng.choice(list(askable))), float("nan")


@dataclass
class FixedOrderPolicy:
    """A static questionnaire: always the same order, the first askable question wins."""

    order: tuple[int, ...]
    name: str = "fixed_order"
    _rank: dict[int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._rank = {e: i for i, e in enumerate(self.order)}

    def choose(
        self, row: FloatRow, askable: Sequence[int], rng: np.random.Generator
    ) -> tuple[int, float]:
        best = min(askable, key=lambda e: self._rank.get(e, len(self._rank) + e))
        return best, float("nan")

    @classmethod
    def from_prior(cls, gain: InformationGain, rng: np.random.Generator) -> FixedOrderPolicy:
        """Order all questions by their information gain at the population prior."""
        blank = np.full(gain.questions.space.n_columns, np.nan, dtype=np.float32)
        scores = gain.gains(blank, range(len(gain.questions.evidences)), rng)
        return cls(tuple(sorted(scores, key=lambda e: (-scores[e], e))))


# ---------------------------------------------------------------------- running a questionnaire


@dataclass
class StopRule:
    max_questions: int = 12
    min_gain: float = 0.0  # stop when no question is expected to tell us more (nats)
    confidence: float | None = None  # stop when the top condition reaches this probability


@dataclass
class Trajectory:
    rows: list[FloatRow]  # state after 0, 1, ..., n questions
    asked: list[str]
    scores: list[float]
    stopped_because: str


def run(
    questions: QuestionSpace,
    policy: Policy,
    complete: FloatRow,
    initial_evidence: str,
    rng: np.random.Generator,
    stop: StopRule,
    posterior: InformationGain | None = None,
) -> Trajectory:
    """Simulate one patient answering truthfully from their complete record."""
    row = questions.start(complete, initial_evidence)
    rows, asked, scores = [row], [], []
    reason = "budget"
    for _ in range(stop.max_questions):
        if (
            stop.confidence is not None
            and posterior is not None
            and float(np.max(posterior.posterior(row))) >= stop.confidence
        ):
            reason = "confident"
            break
        candidates = questions.askable(row)
        if not candidates:
            reason = "no_questions_left"
            break
        e, score = policy.choose(row, candidates, rng)
        if not np.isnan(score) and score <= stop.min_gain:
            reason = "no_information_left"
            break
        row = questions.reveal(row, e, complete)
        rows.append(row)
        asked.append(questions.evidences[e])
        scores.append(score)
    return Trajectory(rows, asked, scores, reason)
