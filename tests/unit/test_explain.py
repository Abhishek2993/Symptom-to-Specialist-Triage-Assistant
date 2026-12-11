"""Explanations: guards, NLI premises, prompts and the explainer's failure behaviour."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from triage.corpus.chunks import Chunk
from triage.explain import guards
from triage.explain.explainer import INSUFFICIENT, Explainer, ExplainerSettings
from triage.explain.nli import (
    DEFAULT_REPO,
    DEFAULT_REVISION,
    FloatArray,
    premises_of,
    split_sentences,
    support,
)
from triage.explain.prompts import EXPLAIN_SYSTEM, explain_request, explain_schema
from triage.llm.base import LLMError, LLMRequest, LLMResponse, ProviderInfo
from triage.paths import CACHE_DIR
from triage.retrieval.retriever import Retriever

# ---------------------------------------------------------------------- guards


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Pneumonia can cause cough and fever.", None),
        ("Acute dystonic reactions are caused by certain drugs.", None),
        ("You have pneumonia.", "diagnosis"),
        ("You most likely have a pulmonary embolism.", "diagnosis"),
        ("Your diagnosis is clear.", "diagnosis"),
        ("It is treated with antibiotics.", "treatment"),
        ("You should take aspirin.", "treatment"),
        ("A dose of 300 mg helps.", "treatment"),
        ("It usually goes away on its own.", "reassurance"),
        ("This is not serious.", "reassurance"),
        ("See a doctor if it gets worse.", "care_advice"),
        ("Call 112 straight away.", "care_advice"),
        ("x" * 401, "too_long"),
    ],
)
def test_check_sentence(text: str, reason: str | None) -> None:
    verdict = guards.check_sentence(text, ["S1"], ["S1", "S2"], ["Pneumonia", "Pulmonary embolism"])
    assert verdict.keep is (reason is None) and verdict.reason == reason


def test_citation_checks() -> None:
    assert guards.check_sentence("Fine.", [], ["S1"], []).reason == "no_citation"
    assert guards.check_sentence("Fine.", ["S9"], ["S1"], []).reason == "unknown_source"
    assert guards.check_sentence(" ", ["S1"], ["S1"], []).reason == "empty"


def test_strip_labels() -> None:
    assert guards.strip_labels("It can cause cough [S1] and fever (S2).") == (
        "It can cause cough and fever."
    )


PASSAGE = (
    "Symptoms include chest pain. If you have sudden chest pain or shortness of breath, "
    "call 911 right away. Rest helps."
)


@pytest.mark.parametrize(
    ("quote", "symptoms", "reason"),
    [
        (
            "If you have sudden chest pain or shortness of breath, call 911 right away",
            ["chest pain, sharp"],
            None,
        ),
        ("Symptoms include chest pain", ["chest pain"], "no_urgency_in_source"),
        ("call 911 right away, always", ["chest pain"], "quote_not_in_source"),
        ("911", ["chest pain"], "quote_too_short"),
        (
            "If you have sudden chest pain or shortness of breath, call 911 right away",
            ["a rash"],
            "not_about_reported_symptoms",
        ),
    ],
)
def test_verify_warning(quote: str, symptoms: list[str], reason: str | None) -> None:
    verdict = guards.verify_warning(quote, PASSAGE, symptoms)
    assert verdict.keep is (reason is None) and verdict.reason == reason


# ---------------------------------------------------------------------- NLI premises

LIST_PASSAGE = (
    "Heart attack symptoms vary.\nThe most common symptoms include:\n- Chest discomfort. It is "
    "often central.\n- Shortness of breath. It can happen at rest.\n- Discomfort in the arms."
)


def test_premises_cover_windows_items_and_whole_lists() -> None:
    premises = premises_of(LIST_PASSAGE, "Heart Attack. Symptoms.")
    assert all(p.startswith("Heart Attack. Symptoms. ") for p in premises)
    assert any("The most common symptoms include: Shortness of breath." in p for p in premises)
    assert any(
        "Chest discomfort. It is often central.; Shortness of breath" in p for p in premises
    ), "a whole list with its intro is one premise"
    assert premises[0].endswith(LIST_PASSAGE)
    assert split_sentences("One. Two? (Three) four.") == ["One.", "Two?", "(Three) four."]


def test_premises_include_single_sentences() -> None:
    """premises-v2: a sentence must be checkable on its own, not only inside a 3-sentence window.

    The real NLI model scores a verbatim sentence 0.99 alone but ~0.001 with two neighbours.
    """
    passage = "First fact here. Second fact here. Third fact here. Fourth fact here."
    premises = premises_of(passage, "Topic. Overview.")
    for sentence in split_sentences(passage):
        assert f"Topic. Overview. {sentence}" in premises
    assert "Topic. Overview. Second fact here. Third fact here." in premises
    assert premises_of("Only one sentence.") == ["Only one sentence."]


class KeywordNLI:
    """Entailed when every word of the hypothesis occurs in the premise."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def scores(self, premises: Sequence[str], hypotheses: Sequence[str]) -> FloatArray:
        out = []
        for p, h in zip(premises, hypotheses, strict=True):
            self.pairs.append((p, h))
            words = [w.strip(".,").lower() for w in h.split()]
            ok = all(w in p.lower() for w in words)
            out.append([1.0 if ok else 0.0, 0.0 if ok else 0.6])
        return np.array(out)


def test_support_needs_every_sentence() -> None:
    nli = KeywordNLI()
    assert support(nli, "Chest discomfort.", [LIST_PASSAGE]).entailment == 1.0
    two = support(nli, "Chest discomfort. Fever.", [LIST_PASSAGE])
    assert two.entailment == 0.0 and two.contradiction == 0.6
    assert support(nli, "Anything.", []).entailment == 0.0
    # the second sentence is checked together with the first (its context)
    assert ("Chest discomfort. Fever.") in [h for _, h in nli.pairs]


# ---------------------------------------------------------------------- prompts


def chunk(cid: str, conditions: tuple[str, ...], text: str) -> Chunk:
    return Chunk(
        id=cid,
        source="medlineplus",
        tier=1,
        document_id=cid,
        title=cid.title(),
        section="Overview",
        url=f"https://example.org/{cid}",
        licence="public-domain",
        attribution="Source: MedlinePlus",
        conditions=conditions,
        text=text,
    )


CHUNKS = [
    chunk(
        "pe", ("Pulmonary embolism",), "Pulmonary embolism causes chest pain and breathlessness."
    ),
    chunk("pe2", ("Pulmonary embolism",), "Call 911 right away if you have sudden chest pain."),
    chunk("cold", ("URTI",), "A cold causes sneezing, a runny nose and a cough."),
    chunk("asthma", ("Asthma",), "Asthma causes wheezing and coughing."),
]


def test_schema_restricts_sources_and_symptoms() -> None:
    schema = explain_schema(2, ["a cough", "a cough", "fever"])
    props = schema["properties"]
    assert props["sentences"]["items"]["properties"]["sources"]["items"]["enum"] == ["S1", "S2"]
    assert props["matched_symptoms"]["items"]["enum"] == ["a cough", "fever"]
    assert props["warning_source"]["enum"] == ["", "S1", "S2"]


def test_request_uses_source_names_and_only_given_text() -> None:
    request = explain_request(
        "Possible NSTEMI / STEMI", ["Heart Attack"], ["chest pain"], ["smoking"], CHUNKS[:1]
    )
    user = request.messages[1].content
    assert user.startswith("Condition: Heart Attack (triage label: Possible NSTEMI / STEMI)")
    assert "- chest pain" in user and "- smoking" in user and "[S1] (Pe: Overview)" in user
    assert request.messages[0].content == EXPLAIN_SYSTEM and request.temperature == 0.0


# ---------------------------------------------------------------------- explainer


class ScriptedLLM:
    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[LLMRequest] = []

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo("fake", "m", "http://127.0.0.1", True, "d")

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, model="m", prompt_tokens=10, completion_tokens=5, seconds=2)


def draft(sentences: list[tuple[str, list[str]]], **extra: object) -> str:
    body: dict[str, object] = {
        "sentences": [{"text": t, "sources": s} for t, s in sentences],
        "matched_symptoms": [],
        "warning_quote": "",
        "warning_source": "",
    }
    return json.dumps(body | extra)


SYMPTOMS = ["chest pain", "breathlessness"]


@pytest.fixture
def make() -> Callable[..., Explainer]:
    def build(llm: ScriptedLLM, max_rank: int = 1) -> Explainer:
        return Explainer(
            Retriever(CHUNKS),
            llm,
            KeywordNLI(),
            ExplainerSettings(method="bm25", max_rank=max_rank, passages=2, retries=1),
        )

    return build


def test_explained_with_citations(make: Callable[..., Explainer]) -> None:
    llm = ScriptedLLM(
        draft(
            [
                ("Pulmonary embolism causes chest pain [S1].", ["S1"]),
                ("It is treated with blood thinners.", ["S1"]),
                ("Pulmonary embolism causes fever.", ["S1"]),
            ],
            matched_symptoms=["chest pain", "made up"],
        )
    )
    out = make(llm).explain("Pulmonary embolism", SYMPTOMS)
    assert out.status == "explained" and out.support_rank == 1
    assert [s.reason for s in out.sentences] == [None, "treatment", "not_entailed"]
    assert out.matched_symptoms == ("chest pain",)
    assert out.display_text() == "Pulmonary embolism causes chest pain. [S1]"
    assert out.citations[0].url == "https://example.org/pe" and out.llm_seconds == 2


def test_no_source_and_weak_support_skip_the_llm(make: Callable[..., Explainer]) -> None:
    llm = ScriptedLLM()
    explainer = make(llm)
    assert explainer.explain("Myocarditis", SYMPTOMS).status == "no_source"
    weak = explainer.explain("URTI", SYMPTOMS)
    assert weak.status == "insufficient" and "weak_support" in weak.notes
    assert weak.display_text() == INSUFFICIENT and llm.requests == []


def test_llm_failures_never_raise(make: Callable[..., Explainer]) -> None:
    failed = make(ScriptedLLM(LLMError("down"), LLMError("down"))).explain(
        "Pulmonary embolism", SYMPTOMS
    )
    assert failed.status == "llm_failed" and failed.attempts == 2
    assert failed.display_text() == INSUFFICIENT
    retried = make(
        ScriptedLLM("not json", draft([("Pulmonary embolism causes chest pain.", ["S1"])]))
    ).explain("Pulmonary embolism", SYMPTOMS)
    assert retried.status == "explained" and retried.attempts == 2
    assert "invalid_json" in retried.notes


def test_all_sentences_removed_means_insufficient(make: Callable[..., Explainer]) -> None:
    out = make(ScriptedLLM(draft([("You have pulmonary embolism.", ["S1"])]))).explain(
        "Pulmonary embolism", SYMPTOMS
    )
    assert out.status == "insufficient" and "all_sentences_removed" in out.notes


def test_warning_needs_verification(make: Callable[..., Explainer]) -> None:
    quote = "Call 911 right away if you have sudden chest pain"
    ok = make(
        ScriptedLLM(
            draft(
                [("Pulmonary embolism causes chest pain.", ["S1"])],
                warning_quote=quote,
                warning_source="S2",
            )
        )
    ).explain("Pulmonary embolism", SYMPTOMS)
    assert ok.warning is not None and ok.warning.citation.chunk_id == "pe2"
    wrong_source = make(
        ScriptedLLM(
            draft(
                [("Pulmonary embolism causes chest pain.", ["S1"])],
                warning_quote=quote,
                warning_source="S1",
            )
        )
    ).explain("Pulmonary embolism", SYMPTOMS)
    assert wrong_source.warning is None and wrong_source.warning_rejected == "quote_not_in_source"


def test_explainer_logs_no_health_data(
    make: Callable[..., Explainer], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    make(ScriptedLLM(LLMError("down"), LLMError("down"))).explain("Pulmonary embolism", SYMPTOMS)
    make(ScriptedLLM(draft([("Pulmonary embolism causes chest pain.", ["S1"])]))).explain(
        "Pulmonary embolism", SYMPTOMS
    )
    assert all(s not in caplog.text for s in SYMPTOMS)


# ---------------------------------------------------------------------- the real NLI model

_NLI_MODEL = (
    CACHE_DIR / "nli" / DEFAULT_REPO.replace("/", "__") / DEFAULT_REVISION / "onnx" / "model.onnx"
)


@pytest.mark.skipif(not _NLI_MODEL.exists(), reason="NLI model not downloaded (make eval-llm)")
def test_real_nli_separates_supported_from_invented() -> None:
    from triage.explain.nli import OnnxNLI

    nli = OnnxNLI()
    passage = (
        "Pulmonary embolism is a sudden blockage in a lung artery. Symptoms include shortness "
        "of breath, chest pain that may get worse with a deep breath, and a fast heartbeat."
    )
    assert support(nli, "Pulmonary embolism can cause shortness of breath.", [passage]).supported(
        0.5
    )
    invented = support(nli, "Pulmonary embolism is caused by a virus.", [passage])
    assert not invented.supported(0.5)
    assert not support(nli, "Swelling in one calf is a sign of a clot.", [passage]).supported(0.5)
