"""Natural-language-inference check: does a cited passage entail an explanation sentence?

Model: ``cross-encoder/nli-deberta-v3-small`` (Apache 2.0, SNLI + MultiNLI), run with ONNX
Runtime on the CPU, pinned to a Hugging Face revision. Downloaded once into
``data/cache/nli/``; no network access afterwards.

A sentence is compared with the whole passage and with every window of one, two or three
consecutive passage sentences, and the highest entailment probability counts (in the spirit of
SummaC, Laban et al. 2022). Passages can exceed the model's 512-token input, and the supporting
fact is often in one place.

``PREMISES_VERSION`` "premises-v2" added the one- and two-sentence windows after the Phase 5
test run: the small NLI model scores a sentence copied word for word at 0.99 against itself but
can drop to 0.001 once two neighbouring sentences surround it, so "premises-v1" (three-sentence
windows only) rejected verbatim quotes. See docs/progress/PHASE_5.md.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import numpy.typing as npt

from triage.paths import CACHE_DIR

DEFAULT_REPO = "cross-encoder/nli-deberta-v3-small"
DEFAULT_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"
FILES = ("onnx/model.onnx", "tokenizer.json", "config.json")
MAX_TOKENS = 512
WINDOW = 3  # largest window; every size from 1 to WINDOW is used
PREMISES_VERSION = "premises-v2"

FloatArray = npt.NDArray[np.float64]
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


class NLIScorer(Protocol):
    def scores(self, premises: Sequence[str], hypotheses: Sequence[str]) -> FloatArray:
        """(n, 2) array: [P(entailment), P(contradiction)] for each pair."""
        ...


@dataclass(frozen=True)
class Support:
    entailment: float  # best over premises
    contradiction: float  # best over premises

    def supported(self, threshold: float) -> bool:
        return self.entailment >= threshold


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


def premises_of(passage: str, heading: str = "") -> list[str]:
    """Premises for one passage, each led by the passage's heading.

    * the whole passage;
    * every window of 1 to 3 consecutive sentences (lines and list items count as boundaries);
    * every list item together with the line that introduces it ("Symptoms include:").

    The heading (document title and section) is part of the source: "Heart Attack. What are
    the symptoms of a heart attack?" is what makes a bare list of symptoms about the condition.
    """
    sentences: list[str] = []
    items: list[str] = []
    lists: dict[int, list[str]] = {}  # intro line index -> its items
    intro, intro_at = "", -1
    for at, raw in enumerate(passage.splitlines()):
        line = raw.strip()
        if not line:
            continue
        is_item = line.startswith(("- ", "* ", "\u2022 "))
        text = line[2:].strip() if is_item else line
        parts = split_sentences(text)
        sentences += parts
        if is_item:
            items.append(f"{intro} {text}".strip())
            lists.setdefault(intro_at, []).append(text)
        elif parts and parts[-1].endswith(":"):
            intro, intro_at = parts[-1], at
        else:
            intro, intro_at = "", -1 - at
    windows = [
        " ".join(sentences[i : i + size])
        for size in range(1, WINDOW + 1)
        for i in range(max(1, len(sentences) - size + 1))
    ]
    blocks = [
        " ".join([lines_intro, "; ".join(entries)]).strip()
        for lines_intro, entries in (
            (_intro_text(passage, k), v) for k, v in lists.items() if len(v) > 1
        )
    ]
    lead = f"{heading.strip()} " if heading.strip() else ""
    return list(dict.fromkeys(lead + p for p in [passage, *windows, *items, *blocks] if p))


def _intro_text(passage: str, index: int) -> str:
    if index < 0:
        return ""
    parts = split_sentences(passage.splitlines()[index].strip())
    return parts[-1] if parts else ""


def support(
    scorer: NLIScorer,
    hypothesis: str,
    passages: Sequence[str],
    headings: Sequence[str] | None = None,
) -> Support:
    heads = list(headings) if headings is not None else [""] * len(passages)
    premises = [
        p for passage, head in zip(passages, heads, strict=True) for p in premises_of(passage, head)
    ]
    parts = split_sentences(hypothesis) or [hypothesis]
    # Each sentence is checked together with the one before it, which supplies its subject
    # ("There may also be mucus drainage..." is about sinusitis only in context).
    claims = [parts[0]] + [f"{parts[k - 1]} {parts[k]}" for k in range(1, len(parts))]
    if not premises:
        return Support(0.0, 0.0)
    # Every sentence of the claim must be entailed by some premise: min over claims of max
    # over premises. Contradiction: the strongest over all pairs (diagnostic only).
    entail, contra = 1.0, 0.0
    for claim in claims:
        result = scorer.scores(premises, [claim] * len(premises))
        entail = min(entail, float(np.max(result[:, 0])))
        contra = max(contra, float(np.max(result[:, 1])))
    return Support(entail, contra)


def download(repo: str, revision: str, target: Path, *, timeout: float = 600.0) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = target / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
        tmp = path.with_suffix(path.suffix + ".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response:
            response.raise_for_status()
            with tmp.open("wb") as handle:
                for block in response.iter_bytes(1 << 20):
                    handle.write(block)
        tmp.replace(path)
    return target


class OnnxNLI:
    def __init__(
        self,
        repo: str = DEFAULT_REPO,
        revision: str = DEFAULT_REVISION,
        cache_dir: Path = CACHE_DIR / "nli",
        *,
        batch_size: int = 16,
        threads: int | None = None,
    ) -> None:
        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer

        root = download(repo, revision, cache_dir / repo.replace("/", "__") / revision)
        self.repo, self.revision, self.batch_size = repo, revision, batch_size
        labels = json.loads((root / "config.json").read_text())["id2label"]
        index = {str(v).lower(): int(k) for k, v in labels.items()}
        self._entail, self._contra = index["entailment"], index["contradiction"]
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS, strategy="only_first")
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(root / "onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self.session.get_inputs()}

    def scores(self, premises: Sequence[str], hypotheses: Sequence[str]) -> FloatArray:
        out: list[FloatArray] = []
        pairs = list(zip(premises, hypotheses, strict=True))
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            encodings = self.tokenizer.encode_batch(batch)
            width = max(len(e.ids) for e in encodings)
            ids = np.zeros((len(batch), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            for row, enc in enumerate(encodings):
                n = len(enc.ids)
                ids[row, :n] = enc.ids
                mask[row, :n] = enc.attention_mask
                types[row, :n] = enc.type_ids
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            logits = self.session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            z = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = z / z.sum(axis=1, keepdims=True)
            out.append(np.stack([probs[:, self._entail], probs[:, self._contra]], axis=1))
        return np.vstack(out) if out else np.zeros((0, 2))
