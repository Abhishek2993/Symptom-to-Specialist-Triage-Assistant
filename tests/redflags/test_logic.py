"""Unit and property tests for the three-valued, monotone condition logic."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from triage.redflags.logic import (
    UNSURE,
    AllOf,
    AnswerValue,
    AnyOf,
    AtLeast,
    Condition,
    ConditionSyntaxError,
    Present,
    Truth,
    evaluate,
    findings_in,
    parse_condition,
    thresholds_in,
)

# ------------------------------------------------------------------ parsing


def test_parse_full_grammar() -> None:
    raw = {"all": ["a", {"any": ["b", {"finding": "s", "at_least": 7}]}]}
    assert parse_condition(raw) == AllOf((Present("a"), AnyOf((Present("b"), AtLeast("s", 7)))))


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"not": "a"}, "negation is not supported"),
        ({"all": []}, "non-empty list"),
        ({"any": "a"}, "non-empty list"),
        ({"all": ["a"], "any": ["b"]}, "unrecognised"),
        ({"finding": "s", "at_least": True}, "integer"),
        ({"finding": "s", "at_least": "7"}, "integer"),
        ({"finding": "", "at_least": 7}, "finding id"),
        ("", "empty finding id"),
        (3, "expected a finding id"),
        ({"all": ["a", {"nope": 1}]}, r"condition\.all\[1\]"),
    ],
)
def test_parse_rejects(raw: object, message: str) -> None:
    with pytest.raises(ConditionSyntaxError, match=message):
        parse_condition(raw)


def test_findings_and_thresholds() -> None:
    condition = parse_condition(
        {
            "any": [
                "a",
                {"all": ["b", {"finding": "s", "at_least": 3}]},
                {"finding": "s", "at_least": 7},
            ]
        }
    )
    assert findings_in(condition) == {"a", "b", "s"}
    assert thresholds_in(condition) == {"s": frozenset({3, 7})}


# ------------------------------------------------------------------ evaluation


@pytest.mark.parametrize(
    ("observations", "expected"),
    [
        ({}, Truth.UNKNOWN),
        ({"a": True}, Truth.TRUE),
        ({"a": False}, Truth.FALSE),
        ({"a": UNSURE}, Truth.UNKNOWN),
    ],
)
def test_present(observations: dict[str, AnswerValue], expected: Truth) -> None:
    assert evaluate(Present("a"), observations) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (6, Truth.FALSE),
        (7, Truth.TRUE),
        (10, Truth.TRUE),
        (UNSURE, Truth.UNKNOWN),
        (True, Truth.UNKNOWN),
    ],
)
def test_at_least(value: AnswerValue, expected: Truth) -> None:
    assert evaluate(AtLeast("s", 7), {"s": value}) is expected


def test_kleene_tables() -> None:
    t, f, u = {"x": True}, {"x": False}, {}
    both = AllOf((Present("x"), Present("y")))
    either = AnyOf((Present("x"), Present("y")))
    assert evaluate(both, {**f}) is Truth.FALSE  # FALSE and UNKNOWN = FALSE
    assert evaluate(both, {**t}) is Truth.UNKNOWN  # TRUE and UNKNOWN = UNKNOWN
    assert evaluate(either, {**t}) is Truth.TRUE  # TRUE or UNKNOWN = TRUE
    assert evaluate(either, {**f}) is Truth.UNKNOWN  # FALSE or UNKNOWN = UNKNOWN
    assert evaluate(either, {**u, "y": False, "x": False}) is Truth.FALSE


# ------------------------------------------------------------------ properties

BOOL_VARS = ("a", "b", "c", "d")
SCALE = "s"
SCALE_MAX = 10

leaves = st.one_of(
    st.sampled_from(BOOL_VARS).map(Present),
    st.integers(1, SCALE_MAX).map(lambda t: AtLeast(SCALE, t)),
)
conditions: st.SearchStrategy[Condition] = st.recursive(
    leaves,
    lambda children: st.one_of(
        st.lists(children, min_size=1, max_size=3).map(lambda c: AllOf(tuple(c))),
        st.lists(children, min_size=1, max_size=3).map(lambda c: AnyOf(tuple(c))),
    ),
    max_leaves=10,
)
_bool_or_missing = st.sampled_from([True, False, UNSURE, None])
_scale_or_missing = st.one_of(st.integers(0, SCALE_MAX), st.sampled_from([UNSURE, None]))


@st.composite
def partial_states(draw: Any) -> dict[str, AnswerValue]:
    state: dict[str, AnswerValue] = {}
    for v in BOOL_VARS:
        value = draw(_bool_or_missing)
        if value is not None:
            state[v] = value
    scale = draw(_scale_or_missing)
    if scale is not None:
        state[SCALE] = scale
    return state


def _is_known(value: object) -> bool:
    return value is not None and value != UNSURE


def _complete(state: dict[str, AnswerValue], low: bool) -> dict[str, AnswerValue]:
    """Fill unknowns with the lowest (``low``) or highest possible values."""
    full: dict[str, AnswerValue] = {}
    for v in BOOL_VARS:
        value = state.get(v)
        full[v] = value if _is_known(value) else (not low)
    scale = state.get(SCALE)
    full[SCALE] = scale if _is_known(scale) else (0 if low else SCALE_MAX)
    return full


@settings(max_examples=500)
@given(conditions, partial_states())
def test_kleene_is_exact_for_monotone_conditions(
    condition: Condition, state: dict[str, AnswerValue]
) -> None:
    """UNKNOWN exactly when the unknowns could still go either way."""
    result = evaluate(condition, state)
    lowest = evaluate(condition, _complete(state, low=True))
    highest = evaluate(condition, _complete(state, low=False))
    expected = (
        Truth.TRUE
        if lowest is Truth.TRUE
        else Truth.FALSE
        if highest is Truth.FALSE
        else Truth.UNKNOWN
    )
    assert result is expected


@settings(max_examples=500)
@given(conditions, partial_states(), st.data())
def test_decided_conditions_never_change_with_more_answers(
    condition: Condition, state: dict[str, AnswerValue], data: st.DataObject
) -> None:
    before = evaluate(condition, state)
    extended = dict(state)
    for v in BOOL_VARS:
        if not _is_known(extended.get(v)):
            extended[v] = data.draw(st.booleans())
    if not _is_known(extended.get(SCALE)):
        extended[SCALE] = data.draw(st.integers(0, SCALE_MAX))
    after = evaluate(condition, extended)
    if before is not Truth.UNKNOWN:
        assert after is before


@settings(max_examples=500)
@given(conditions, partial_states(), st.sampled_from([*BOOL_VARS, SCALE]))
def test_answering_more_severely_never_unfires(
    condition: Condition, state: dict[str, AnswerValue], var: str
) -> None:
    """Monotonicity: "no" -> "yes", or a higher pain score, never turns TRUE into not-TRUE."""
    if evaluate(condition, state) is not Truth.TRUE:
        return
    raised = dict(state)
    if var == SCALE:
        current = raised.get(SCALE)
        if isinstance(current, int) and not isinstance(current, bool):
            raised[SCALE] = SCALE_MAX
    elif raised.get(var) is False:
        raised[var] = True
    assert evaluate(condition, raised) is Truth.TRUE
