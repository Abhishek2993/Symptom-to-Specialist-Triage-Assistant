from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from defusedxml import ElementTree
from pydantic import ValidationError

from triage.corpus import medlineplus, pmc
from triage.corpus.build import build, check_lock, write_lock
from triage.corpus.chunks import MAX_WORDS, TARGET_WORDS, read_chunks, window
from triage.corpus.licences import agrees, licence_from_jats
from triage.corpus.manifest import DEFAULT_MANIFEST_PATH, CorpusManifest, load_manifest
from triage.knowledge.conditions import load_condition_map

# ---------------------------------------------------------------------- fixtures

MPLUS_XML = """<?xml version="1.0"?>
<health-topics total="3" date-generated="12/09/2026">
<health-topic title="Asthma" url="https://medlineplus.gov/asthma.html" id="2" language="English">
<full-summary>&lt;h3&gt;What is asthma?&lt;/h3&gt;&lt;p&gt;Asthma is a chronic lung disease.
It causes &lt;a href="x"&gt;wheezing&lt;/a&gt; and coughing.&lt;/p&gt;
&lt;h3&gt;What are the symptoms?&lt;/h3&gt;&lt;ul&gt;&lt;li&gt;Chest tightness&lt;/li&gt;
&lt;li&gt;Shortness of breath&lt;/li&gt;&lt;/ul&gt;</full-summary>
</health-topic>
<health-topic title="Asma" url="https://medlineplus.gov/spanish/asthma.html" id="3" language="Spanish">
<full-summary>&lt;p&gt;El asma ...&lt;/p&gt;</full-summary>
</health-topic>
<health-topic title="Common Cold" url="https://medlineplus.gov/commoncold.html" id="9" language="English">
<full-summary>&lt;p&gt;Sneezing, sore throat, a stuffy nose.&lt;/p&gt;</full-summary>
</health-topic>
</health-topics>"""


def jats(licence_block: str, body: str = "") -> bytes:
    body = body or (
        "<sec><title>1. Introduction</title><p>Pulmonary embolism causes sudden "
        "breathlessness <xref>[1]</xref> and chest pain.</p></sec>"
        "<sec><title>Conflicts of Interest</title><p>None.</p></sec>"
    )
    return f"""<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
<contrib-group><contrib contrib-type="author"><name><surname>Smith</surname></name></contrib>
<contrib contrib-type="author"><name><surname>Lee</surname></name></contrib></contrib-group>
<permissions>{licence_block}</permissions>
<abstract><p>A review of pulmonary embolism.</p></abstract>
</article-meta></front><body>{body}</body></article>""".encode()


CC_BY = (
    "<license><license-p>Distributed under <ext-link xlink:href="
    '"https://creativecommons.org/licenses/by/4.0/">CC BY</ext-link>.</license-p></license>'
)
CC_BY_ND = (
    '<license xlink:href="https://creativecommons.org/licenses/by-nc-nd/4.0/">'
    "<license-p>CC BY-NC-ND</license-p></license>"
)


def manifest_dict(pmc_licence: str = "CC-BY-4.0") -> dict[str, Any]:
    article = {
        "pmcid": "PMC1",
        "pmid": "1",
        "doi": "10.1/x",
        "title": "PE review.",
        "journal": "J",
        "year": 2024,
        "licence": pmc_licence,
        "relevance": "core",
    }
    return {
        "version": "0.0.1",
        "review_status": "draft",
        "medlineplus_snapshot": "2026-12-09",
        "sources": {},
        "conditions": [
            {
                "name": "Bronchospasm / acute asthma exacerbation",
                "medlineplus": [
                    {"id": "2", "title": "Asthma", "url": "u", "fit": "specific"},
                ],
            },
            {
                "name": "URTI",
                "medlineplus": [{"id": "9", "title": "Common Cold", "url": "u", "fit": "specific"}],
            },
            {"name": "Pulmonary embolism", "pmc": [article, article | {"pmcid": "PMC2"}]},
            {"name": "Myocarditis"},
        ],
    }


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    (raw / "medlineplus").mkdir(parents=True)
    with zipfile.ZipFile(raw / "medlineplus" / "mplus_topics_2026-12-09.zip", "w") as archive:
        archive.writestr("mplus_topics_2026-12-09.xml", MPLUS_XML)
    (raw / "pmc").mkdir()
    (raw / "pmc" / "PMC1.xml").write_bytes(jats(CC_BY))
    (raw / "pmc" / "PMC2.xml").write_bytes(jats(CC_BY_ND))
    return raw


# ---------------------------------------------------------------------- manifest


def test_shipped_manifest_is_valid_and_complete() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    names = {c.name for c in manifest.conditions}
    assert names == set(load_condition_map().by_name())
    for condition in manifest.conditions:
        for article in condition.pmc:
            assert "-ND" not in article.licence
    without = sorted(c.name for c in manifest.conditions if not c.has_sources)
    assert without == ["Myocarditis", "PSVT"]


@pytest.mark.parametrize("licence", ["CC-BY-NC-ND-4.0", "CC-BY-ND", "all-rights-reserved", ""])
def test_manifest_rejects_disallowed_licences(licence: str) -> None:
    with pytest.raises(ValidationError, match="not allowed"):
        CorpusManifest.model_validate(manifest_dict(licence))


def test_manifest_rejects_duplicates() -> None:
    raw = manifest_dict()
    raw["conditions"].append({"name": "URTI"})
    with pytest.raises(ValidationError, match="duplicate condition"):
        CorpusManifest.model_validate(raw)


def test_manifest_indexes() -> None:
    manifest = CorpusManifest.model_validate(manifest_dict())
    assert manifest.medlineplus_topics() == {
        "2": ["Bronchospasm / acute asthma exacerbation"],
        "9": ["URTI"],
    }
    article, conditions = manifest.pmc_articles()["PMC1"]
    assert conditions == ["Pulmonary embolism"] and not article.non_commercial


# ---------------------------------------------------------------------- licences


@pytest.mark.parametrize(
    ("block", "expected", "adaptable"),
    [
        (CC_BY, "CC-BY-4.0", True),
        (CC_BY_ND, "CC-BY-NC-ND-4.0", False),
        (
            '<license license-type="open-access"><license-p>This is an open access article '
            "under the CC BY-NC 4.0 licence.</license-p></license>",
            "CC-BY-NC-4.0",
            True,
        ),
        ("<license><license-p>All rights reserved.</license-p></license>", None, False),
        (
            "<license><license-p>This is an Open Access article distributed under the terms of "
            "the Creative\nCommons Attribution License, which permits unrestricted use."
            "</license-p></license>",
            "CC-BY",
            True,
        ),
        (
            "<license><license-p>Licensed under the Creative Commons Attribution-NonCommercial-"
            "NoDerivatives 4.0 International License.</license-p></license>",
            "CC-BY-NC-ND-4.0",
            False,
        ),
        (
            "<license><license-p>Creative Commons Attribution-NonCommercial-ShareAlike License "
            "4.0</license-p></license>",
            "CC-BY-NC-SA-4.0",
            True,
        ),
        (
            "<license><license-p>This publication is in the public domain and is therefore "
            "without copyright.</license-p></license>",
            "public-domain",
            True,
        ),
        (
            "<license><license-p>This work is not in the public domain.</license-p></license>",
            None,
            False,
        ),
        ("", None, False),
    ],
)
def test_licence_from_jats(block: str, expected: str | None, adaptable: bool) -> None:
    found = licence_from_jats(ElementTree.fromstring(jats(block)))
    assert found.licence == expected and found.allows_adaptation is adaptable


def test_licence_agreement() -> None:
    assert agrees("CC-BY-4.0", "CC-BY-4.0")
    assert agrees("CC-BY", "CC-BY-4.0")
    assert not agrees("CC-BY-4.0", "CC-BY-NC-4.0")
    assert not agrees("CC-BY-3.0", "CC-BY-4.0")


# ---------------------------------------------------------------------- parsing and chunking


def test_window_groups_and_splits() -> None:
    short = ["one two three"] * 3
    assert window(short) == ["one two three\none two three\none two three"]
    long_paragraph = ". ".join(["word " * 20] * 30)  # ~600 words
    pieces = window([long_paragraph])
    assert len(pieces) > 1
    assert all(len(p.split()) <= MAX_WORDS for p in pieces)
    many = ["w " * 100] * 5
    assert all(len(p.split()) <= TARGET_WORDS + 100 for p in window(many))


def test_medlineplus_parsing(raw_dir: Path) -> None:
    topics = medlineplus.read_topics(
        raw_dir / "medlineplus" / "mplus_topics_2026-12-09.zip", {"2", "3", "9"}
    )
    assert set(topics) == {"2", "9"}  # Spanish dropped
    asthma = topics["2"]
    assert [h for h, _ in asthma.sections] == ["What is asthma?", "What are the symptoms?"]
    assert asthma.sections[0][1][0].startswith(
        "Asthma is a chronic lung disease. It causes wheezing"
    )
    assert asthma.sections[1][1] == ("- Chest tightness", "- Shortness of breath")
    assert topics["9"].sections[0][0] == "Overview"


def test_pmc_parse_and_verify() -> None:
    manifest = CorpusManifest.model_validate(manifest_dict())
    article, _ = manifest.pmc_articles()["PMC1"]
    parsed = pmc.parse_article("PMC1", jats(CC_BY))
    assert pmc.verify(article, parsed) is None
    headings = [h for h, _ in parsed.sections]
    assert headings == ["Abstract", "1. Introduction"]  # conflicts section skipped
    assert (
        "[1]" not in parsed.sections[1][1][0]
        and "breathlessness and chest pain" in (parsed.sections[1][1][0])
    )
    assert parsed.authors_short == "Smith et al"
    assert "Licence: CC-BY-4.0" in pmc.attribution(article, parsed)
    nd = pmc.parse_article("PMC2", jats(CC_BY_ND))
    assert "does not allow adaptation" in str(pmc.verify(article, nd))
    nc = pmc.parse_article("PMC1", jats(CC_BY.replace("/by/", "/by-nc/")))
    assert "differs from manifest" in str(pmc.verify(article, nc))
    none = pmc.parse_article("PMC1", jats(""))
    assert "no Creative Commons or public-domain" in str(pmc.verify(article, none))


# ---------------------------------------------------------------------- build


def test_build_offline(raw_dir: Path, tmp_path: Path) -> None:
    manifest = CorpusManifest.model_validate(manifest_dict())
    out = tmp_path / "corpus"
    chunks, result = build(manifest, raw_dir, out)
    report = result["report"]
    assert report["pmc"]["PMC1"].startswith("ok: CC-BY-4.0")
    assert report["pmc"]["PMC2"].startswith("dropped: licence CC-BY-NC-ND-4.0")
    assert report["conditions_without_chunks"] == ["Myocarditis"]
    assert {c.source for c in chunks} == {"medlineplus", "pmc"}
    assert all(c.licence != "CC-BY-NC-ND-4.0" for c in chunks)
    assert read_chunks(out / "chunks.jsonl") == chunks
    assert json.loads((out / "build_report.json").read_text())["n_chunks"] == len(chunks)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))

    lock = tmp_path / "lock.json"
    write_lock(manifest, result["files"], lock)
    assert check_lock(result["files"], lock) == []
    (raw_dir / "pmc" / "PMC1.xml").write_bytes(jats(CC_BY, "<p>changed</p>"))
    _, changed = build(manifest, raw_dir, out)
    assert check_lock(changed["files"], lock) == ["pmc/PMC1.xml: sha256 differs"]
    assert check_lock(changed["files"], tmp_path / "none.json")[0].startswith("no lock file")


def test_build_reports_missing_sources(raw_dir: Path, tmp_path: Path) -> None:
    (raw_dir / "pmc" / "PMC1.xml").unlink()
    raw = manifest_dict()
    raw["conditions"][0]["medlineplus"].append(
        {"id": "404", "title": "Gone", "url": "u", "fit": "mentions"}
    )
    manifest = CorpusManifest.model_validate(raw)
    _, result = build(manifest, raw_dir, tmp_path / "c")
    assert result["report"]["pmc"]["PMC1"] == "dropped: full text not available"
    assert result["report"]["medlineplus"]["404"] == "missing from snapshot"
    assert yaml.safe_dump(result["report"])  # serialisable
