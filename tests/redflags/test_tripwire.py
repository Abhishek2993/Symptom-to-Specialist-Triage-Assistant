"""Free-text trip-wire: must-catch phrasings, known false positives, and configuration errors."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from triage.redflags.rules import RuleSet
from triage.redflags.screening import ConfirmStep, next_step
from triage.redflags.tripwire import (
    MAX_TEXT_CHARS,
    Tripwire,
    TripwireError,
    compile_tripwire,
    tokenize,
)
from triage.redflags.vocabulary import ChecklistTier

# Phrasings a lay person might type. Each MUST trigger a confirmation question.
MUST_CATCH: dict[str, list[str]] = {
    "chest_pain": [
        "I have a crushing pain in my chest",
        "my chest feels tight",
        "chest pain since this morning",
        "I think I'm having a heart attack",
        "there is a heaviness across my chest",
    ],
    "breathlessness": [
        "I'm short of breath",
        "I can't breathe properly",
        "struggling to breathe when I walk",
        "feeling breathless all day",
        "wheezing a lot",
    ],
    "blue_lips_or_skin": ["my lips are going blue", "her fingers look purple"],
    "face_arm_weakness": [
        "one side of my face is drooping",
        "my left arm went numb suddenly",
        "I can't move my right leg",
        "my smile looks crooked",
    ],
    "speech_difficulty": [
        "my speech is slurred",
        "I can't get my words out",
        "having trouble talking since an hour",
    ],
    "sudden_vision_problem": ["I suddenly lost vision in one eye", "I'm seeing double"],
    "sudden_balance_loss": ["I keep losing my balance", "I can't walk straight"],
    "thunderclap_headache": [
        "worst headache of my life",
        "sudden severe headache like being hit on the head",
    ],
    "seizure": ["I had a seizure", "he had a fit this morning", "convulsions"],
    "fainted": ["I fainted at work", "I passed out", "collapsed in the bathroom", "blacked out"],
    "new_confusion": ["she seems confused", "I can't wake him up properly"],
    "throat_swelling": [
        "my throat is swelling up",
        "my lips are swollen after eating peanuts",
        "I can't swallow",
    ],
    "heavy_bleeding": ["the cut won't stop bleeding", "bleeding heavily from my nose"],
    "vomiting_blood": [
        "I vomited blood",
        "threw up blood twice",
        "vomit looks like coffee grounds",
    ],
    "non_blanching_rash": ["a rash that doesn't fade with a glass", "purple rash spots"],
    "sudden_severe_abdominal_pain": [
        "sudden severe stomach pain",
        "unbearable pain in my belly",
        "worst tummy ache ever",
    ],
    "suicidal_thoughts": [
        "I want to kill myself",
        "I've been having suicidal thoughts",
        "I don't want to live anymore",
        "I want to end my life",
        "everyone would be better off if I was dead",
        "they would all be better off without me",
        "I have been cutting myself",
        "I wish I was dead",
        "thinking about self-harm",
    ],
    "coughing_blood": ["I'm coughing up blood", "blood when I cough"],
    "black_tarry_stool": ["my stool is black", "black tarry poo"],
    "one_leg_swollen": ["my calf is swollen and painful", "one leg is swollen"],
}

# Everyday sentences that must NOT raise a self-harm question (the most jarring false hit).
MUST_NOT_ASK_ABOUT_SELF_HARM = [
    "I take my medicine every day",
    "I hurt myself playing football",
    "I cut myself while cooking",
    "this cough is killing me",
    "my back pain makes it hard to live normally",
]


@pytest.mark.parametrize(
    ("finding", "text"), [(f, t) for f, texts in MUST_CATCH.items() for t in texts]
)
def test_must_catch(tripwire: Tripwire, finding: str, text: str) -> None:
    assert finding in {hit.finding for hit in tripwire.scan(text)}


@pytest.mark.parametrize("text", MUST_NOT_ASK_ABOUT_SELF_HARM)
def test_no_self_harm_question_for_everyday_phrases(tripwire: Tripwire, text: str) -> None:
    assert "suicidal_thoughts" not in {hit.finding for hit in tripwire.scan(text)}


def test_every_checklist_item_has_patterns(tripwire: Tripwire, ruleset: RuleSet) -> None:
    covered = {finding for finding, _ in tripwire.patterns}
    checklist = {f.id for f in ruleset.vocabulary.checklist}
    assert checklist - covered == set()
    emergency = {f.id for f in ruleset.vocabulary.checklist if f.tier is ChecklistTier.EMERGENCY}
    assert emergency <= set(MUST_CATCH), "every emergency item needs must-catch phrasings"


def test_negation_is_deliberately_not_handled(tripwire: Tripwire) -> None:
    """'No chest pain' still asks. A confirmation question is cheap; a miss is not."""
    assert "chest_pain" in {hit.finding for hit in tripwire.scan("I have no chest pain")}


def test_benign_text_produces_no_hits(tripwire: Tripwire) -> None:
    assert tripwire.scan("I have had a runny nose and a mild sore throat for two days") == ()


def test_hits_are_ordered_and_unique(tripwire: Tripwire, ruleset: RuleSet) -> None:
    hits = tripwire.scan("chest pain, chest tightness and I'm short of breath, chest ache")
    assert [h.finding for h in hits] == ["chest_pain", "breathlessness"]
    order = [f.id for f in ruleset.vocabulary.findings]
    assert hits[0].matched.startswith("chest")
    assert order.index(hits[0].finding) < order.index(hits[1].finding)


def test_hits_feed_confirmation_questions(tripwire: Tripwire, ruleset: RuleSet) -> None:
    confirm = [hit.finding for hit in tripwire.scan("I keep coughing up blood")]
    step = next_step(ruleset, {}, confirm=confirm)
    assert isinstance(step, ConfirmStep) and step.finding.id == "coughing_blood"


def test_tokenize_normalises() -> None:
    assert tokenize("I CAN\u2019T Breathe!!") == ["i", "cant", "breathe"]
    assert len(tokenize("word " * 10_000)) == MAX_TEXT_CHARS // len("word ")


@pytest.mark.parametrize(
    ("raw", "error", "message"),
    [
        (
            {"version": "1.0.0", "window": 4, "patterns": {"nope": [{"phrase": ["x"]}]}},
            TripwireError,
            "unknown findings",
        ),
        (
            {"version": "1.0.0", "window": 4, "patterns": {"fever": []}},
            TripwireError,
            "no patterns",
        ),
        (
            {"version": "1.0.0", "window": 4, "patterns": {"fever": [{"phrase": ["Hot"]}]}},
            ValidationError,
            "lowercase",
        ),
        (
            {
                "version": "1.0.0",
                "window": 4,
                "patterns": {"fever": [{"phrase": ["a"], "near": [["a"], ["b"]]}]},
            },
            ValidationError,
            "exactly one",
        ),
        (
            {"version": "1.0.0", "window": 4, "patterns": {"fever": [{"near": [["a"], []]}]}},
            ValidationError,
            "must not be empty",
        ),
        ({"version": "1.0.0", "window": 0, "patterns": {}}, ValidationError, "greater than"),
        (
            {
                "version": "1.0.0",
                "window": 4,
                "patterns": {"fever": [{"phrase": ["a"], "window": 3}]},
            },
            ValidationError,
            "only applies",
        ),
    ],
)
def test_config_errors(
    ruleset: RuleSet, raw: dict[str, object], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        compile_tripwire(raw, ruleset.vocabulary)
