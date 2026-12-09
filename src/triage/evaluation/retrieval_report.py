"""Markdown report + figure for the Phase 4 retrieval evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from triage.evaluation.report import INK_2, SURFACE, SYNTHETIC_BANNER, _pct, _style

METHOD_LABEL = {"bm25": "BM25", "dense": "Dense (BGE-small)", "hybrid": "Hybrid (RRF)"}


def plot_support(payload: Mapping[str, Any], path: Path) -> None:
    grid = payload["test"]["max_rank_grid"]
    ranks = [row["max_rank"] for row in grid]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.plot(
        ranks,
        [100 * r["true_support"] for r in grid],
        "-",
        color="#2a78d6",
        marker="o",
        linewidth=2,
        markersize=5,
        label="True condition supported",
    )
    ax.plot(
        ranks,
        [100 * r["wrong_support"] for r in grid],
        "-",
        color="#eb6834",
        marker="s",
        linewidth=2,
        markersize=5,
        label="Plausible wrong condition supported",
    )
    chosen = payload["chosen"]["max_rank"]
    ax.axvline(chosen, color=INK_2, linestyle=":", linewidth=1.2)
    ax.annotate(
        f"chosen on validation: {chosen}",
        (chosen, 4),
        xytext=(6, 0),
        textcoords="offset points",
        color=INK_2,
        fontsize=8,
    )
    method = METHOD_LABEL[payload["chosen"]["method"]]
    _style(ax, f"Grounding support vs. rank cut-off ({method}, test)", "Max rank", "Share (%)")
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def render(payload: Mapping[str, Any]) -> str:
    out: list[str] = []
    if payload["evaluation_provenance"]["synthetic_data"]:
        out.append(SYNTHETIC_BANNER)
    corpus, test = payload["corpus"], payload["test"]
    chosen = payload["chosen"]
    out += [
        f"# Retrieval evaluation: {payload['name']}",
        "",
        "Queries are DDXPlus test patients' own symptoms in words; the corpus is the "
        "open-licence corpus built from `knowledge/corpus_manifest.yaml`. Protocol: "
        "`docs/EVALUATION.md` §3b. 95% bootstrap CIs in brackets.",
        "",
        f"- Corpus: **{corpus['n_chunks']:,} passages** "
        f"({', '.join(f'{k}: {v:,}' for k, v in corpus['chunks_by_source'].items())}); "
        f"MedlinePlus snapshot {corpus['medlineplus_snapshot']}; "
        f"{corpus['conditions_with_chunks']} of 49 conditions have passages. "
        f"No source: {', '.join(corpus['conditions_without_chunks']) or 'none'}.",
        f"- Articles dropped at build time (licence or content check): "
        f"{len(corpus['dropped_articles'])}.",
        f"- Embedding model: `{payload['embedding_model']}` (local, CPU).",
        f"- Test queries: {payload['n_test']:,} adults ({payload['n_test_covered']:,} whose "
        f"condition has passages); validation: {payload['n_validation']:,}.",
        f"- **Chosen on validation:** method = {METHOD_LABEL[chosen['method']]} (highest MRR), "
        f"support cut-off = top {chosen['max_rank']} conditions (largest true minus wrong "
        "support).",
        "",
        "## 1. Search: does a passage about the true condition come first?",
        "",
        "Unrestricted search over all passages, for patients whose condition has passages.",
        "",
        "| Method | Hit@1 | Hit@3 | Hit@10 | MRR | Condition ranked 1st | Condition in top 3 |",
        "|---|---|---|---|---|---|---|",
    ]
    for method, s in test["search"].items():
        out.append(
            f"| {METHOD_LABEL[method]} | {_pct(s['hit@1'])} | {_pct(s['hit@3'])} | "
            f"{_pct(s['hit@10'])} | {s['mrr']['value']:.3f} | {_pct(s['condition@1'])} | "
            f"{_pct(s['condition@3'])} |"
        )
    outcome = test["true_condition_outcome"]
    out += [
        "",
        "## 2. Grounding support",
        "",
        f"A candidate is explained only if its sources rank in the top {chosen['max_rank']} "
        "conditions for the patient's symptoms. True condition vs. the most likely *other* "
        "condition in the patient's DDXPlus differential:",
        "",
        "| Method | True condition supported | Plausible wrong condition supported |",
        "|---|---|---|",
    ]
    for method, s in test["support"].items():
        out.append(
            f"| {METHOD_LABEL[method]} | {_pct(s['true_support'])} | {_pct(s['wrong_support'])} |"
        )
    out += [
        "",
        "![Support vs. rank cut-off](support_vs_rank.png)",
        "",
        f"For the true condition ({METHOD_LABEL[chosen['method']]}): "
        f"{100 * outcome['supported']:.1f}% supported, {100 * outcome['weak']:.1f}% weak "
        f"(sources exist but do not clearly match the symptoms), "
        f"{100 * outcome['no_source']:.1f}% no source at all. Weak and no-source candidates get "
        '"insufficient information - see a general physician" instead of an explanation.',
        "",
        f"Top-3 passages within the true condition come from MedlinePlus "
        f"{100 * test['tier_share_top3']['medlineplus']:.0f}% and PMC reviews "
        f"{100 * test['tier_share_top3']['pmc']:.0f}% of the time.",
        "",
        "## 3. By condition (chosen method and cut-off)",
        "",
        "| Condition | MedlinePlus topics | PMC reviews | Passages | Test patients | "
        "True supported | Median rank | Wrong supported |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.0f}%"

    rows = sorted(
        payload["per_condition"].items(),
        key=lambda kv: (kv[1]["true_support"] is None, kv[1]["true_support"] or 0.0),
    )
    for name, c in rows:
        n_chunks = sum(c["chunks"].values())
        rank = "-" if c["median_rank"] in (None, float("inf")) else f"{c['median_rank']:.0f}"
        out.append(
            f"| {name} | {'; '.join(c['medlineplus_topics']) or '-'} | {c['pmc_articles']} | "
            f"{n_chunks} | {c['n_test']} | {fmt(c['true_support'])} | {rank} | "
            f"{fmt(c['wrong_support'])} |"
        )
    out += ["", "## 4. Examples (first test patients)", ""]
    for ex in payload["examples"]:
        out.append(
            f"- **{ex['condition']}**: {ex['status']} (rank {ex['rank']}). "
            f"Symptoms: *{ex['query'][:220]}{'...' if len(ex['query']) > 220 else ''}*"
        )
        for p in ex["passages"]:
            out.append(f'  - [{p["source"]}] {p["title"]} / {p["section"]}: "{p["excerpt"]}"')
            out.append(f"    {p['attribution']}")
    out += [
        "",
        "## 5. How to read these numbers",
        "",
        "- DDXPlus symptoms are generated from a knowledge base, not written by patients. Real "
        "free-text descriptions are vaguer; these numbers are optimistic for search.",
        "- Support is measured against the corpus as licensed today. Conditions with no or only "
        "broad sources are under-supported by design: the system abstains rather than explain "
        "from a page about something else.",
        "- This evaluates retrieval only. Whether a generated explanation is faithful to its "
        "passages is measured in Phase 5.",
        "",
        "## Provenance",
        "",
        "```json",
        json.dumps(payload["evaluation_provenance"], indent=2),
        "```",
        "",
    ]
    return "\n".join(out)


def write_retrieval_report(payload: Mapping[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(payload, indent=2, default=float) + "\n")
    plot_support(payload, out / "support_vs_rank.png")
    (out / "report.md").write_text(render(payload))
