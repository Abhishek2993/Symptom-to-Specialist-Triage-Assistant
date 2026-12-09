"""Build the corpus: download manifest sources, verify licences, write chunks and a lock.

Usage::

    python -m triage.corpus.build             # download (if needed) and build
    python -m triage.corpus.build --offline   # build from files already downloaded

Outputs (git-ignored, under ``data/``): raw downloads in ``data/raw/corpus/``, chunks in
``data/corpus/chunks.jsonl`` and a build report. The committed ``manifests/corpus.lock.json``
records the SHA-256 of every downloaded file and the licence found in it, so a rebuild can be
checked against the corpus that produced the published results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from triage.corpus import medlineplus, pmc
from triage.corpus.chunks import Chunk, write_chunks
from triage.corpus.manifest import CorpusManifest, load_manifest
from triage.paths import CORPUS_DIR, MANIFESTS_DIR, RAW_CORPUS_DIR

CHUNKS_FILE = "chunks.jsonl"
REPORT_FILE = "build_report.json"
LOCK_PATH = MANIFESTS_DIR / "corpus.lock.json"
USER_AGENT = "triage-assistant-corpus-builder/0.1 (research prototype)"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(client: httpx.Client, url: str, target: Path, attempts: int = 4) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        try:
            response = client.get(url)
            response.raise_for_status()
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(response.content)
            tmp.replace(target)
            return
        except httpx.HTTPError:
            if attempt == attempts - 1:
                raise
            time.sleep(2.0 * (attempt + 1))


def fetch(manifest: CorpusManifest, raw_dir: Path, *, log: bool = True) -> None:
    with httpx.Client(
        timeout=120.0, headers={"User-Agent": USER_AGENT}, follow_redirects=True
    ) as client:
        snapshot = raw_dir / "medlineplus" / f"mplus_topics_{manifest.medlineplus_snapshot}.zip"
        if not snapshot.exists():
            _download(client, medlineplus.snapshot_url(manifest.medlineplus_snapshot), snapshot)
            if log:
                print(f"downloaded {snapshot.name}")
        for pmcid in sorted(manifest.pmc_articles()):
            target = raw_dir / "pmc" / f"{pmcid}.xml"
            if not target.exists():
                try:
                    _download(client, pmc.FULL_TEXT_URL.format(pmcid=pmcid), target)
                    if log:
                        print(f"downloaded {pmcid}")
                except httpx.HTTPError as error:  # reported by build() as missing
                    if log:
                        print(f"FAILED {pmcid}: {error}")
                time.sleep(0.3)  # be polite to the public API


def build(
    manifest: CorpusManifest, raw_dir: Path, out_dir: Path
) -> tuple[list[Chunk], dict[str, Any]]:
    snapshot = raw_dir / "medlineplus" / f"mplus_topics_{manifest.medlineplus_snapshot}.zip"
    mplus_chunks, mplus_report = medlineplus.build_chunks(manifest, snapshot)
    chunks: list[Chunk] = list(mplus_chunks)
    files: dict[str, dict[str, str]] = {
        f"medlineplus/{snapshot.name}": {"sha256": sha256(snapshot), "licence": "public-domain"}
    }
    pmc_report: dict[str, str] = {}
    for pmcid, (article, conditions) in sorted(manifest.pmc_articles().items()):
        path = raw_dir / "pmc" / f"{pmcid}.xml"
        if not path.exists():
            pmc_report[pmcid] = "dropped: full text not available"
            continue
        parsed = pmc.parse_article(pmcid, path.read_bytes())
        problem = pmc.verify(article, parsed)
        files[f"pmc/{path.name}"] = {
            "sha256": sha256(path),
            "licence": parsed.licence.licence or "none",
        }
        if problem:
            pmc_report[pmcid] = f"dropped: {problem}"
            continue
        made = list(pmc.article_chunks(article, parsed, conditions))
        chunks.extend(made)
        pmc_report[pmcid] = f"ok: {parsed.licence.licence}, {len(made)} chunks"

    per_condition: dict[str, Counter[str]] = {c.name: Counter() for c in manifest.conditions}
    for chunk in chunks:
        for condition in chunk.conditions:
            per_condition[condition][chunk.source] += 1
    report: dict[str, Any] = {
        "manifest_version": manifest.version,
        "medlineplus_snapshot": manifest.medlineplus_snapshot,
        "n_chunks": len(chunks),
        "chunks_by_source": dict(Counter(c.source for c in chunks)),
        "medlineplus": mplus_report,
        "pmc": pmc_report,
        "chunks_per_condition": {k: dict(v) for k, v in sorted(per_condition.items())},
        "conditions_without_chunks": sorted(k for k, v in per_condition.items() if not v),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_chunks(chunks, out_dir / CHUNKS_FILE)
    (out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2) + "\n")
    return chunks, {"report": report, "files": files}


def write_lock(manifest: CorpusManifest, files: dict[str, dict[str, str]], path: Path) -> None:
    payload = {
        "description": "SHA-256 and licence found for every corpus source file. "
        "Written by `python -m triage.corpus.build --write-lock`.",
        "manifest_version": manifest.version,
        "medlineplus_snapshot": manifest.medlineplus_snapshot,
        "files": dict(sorted(files.items())),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n")


def check_lock(files: dict[str, dict[str, str]], path: Path) -> list[str]:
    """Differences between the downloaded files and the committed lock."""
    if not path.exists():
        return [f"no lock file at {path}"]
    locked: dict[str, dict[str, str]] = json.loads(path.read_text())["files"]
    problems = [f"{name}: not in lock" for name in files if name not in locked]
    problems += [f"{name}: missing" for name in locked if name not in files]
    problems += [
        f"{name}: sha256 differs"
        for name, entry in files.items()
        if name in locked and locked[name]["sha256"] != entry["sha256"]
    ]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the open-licence corpus")
    parser.add_argument("--offline", action="store_true", help="do not download")
    parser.add_argument("--write-lock", action="store_true", help="(re)write the lock file")
    parser.add_argument("--raw-dir", type=Path, default=RAW_CORPUS_DIR)
    parser.add_argument("--out-dir", type=Path, default=CORPUS_DIR)
    args = parser.parse_args(argv)
    manifest = load_manifest()
    if not args.offline:
        fetch(manifest, args.raw_dir)
    chunks, result = build(manifest, args.raw_dir, args.out_dir)
    report = result["report"]
    dropped = {k: v for k, v in report["pmc"].items() if v.startswith("dropped")}
    print(f"{len(chunks):,} chunks ({report['chunks_by_source']}); {len(dropped)} articles dropped")
    for pmcid, reason in dropped.items():
        print(f"  {pmcid}: {reason}")
    print(f"conditions without any chunk: {report['conditions_without_chunks']}")
    if args.write_lock:
        write_lock(manifest, result["files"], LOCK_PATH)
        print(f"wrote {LOCK_PATH}")
        return 0
    problems = check_lock(result["files"], LOCK_PATH)
    for problem in problems:
        print(f"LOCK MISMATCH {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
