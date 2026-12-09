"""Reproducible download of the DDXPlus English release from figshare.

Integrity is checked twice:

1. against the MD5 that figshare computes for each file (``computed_md5``), and
2. against a lock file committed to this repository (``manifests/ddxplus_en.lock.json``)
   holding size, MD5 and SHA-256. The lock file is written once with ``--write-lock`` and
   then fails loudly if the upstream files ever change, so evaluation results remain tied to
   an exact dataset version.

Usage::

    python -m triage.data.download --dest data/raw/ddxplus --lock manifests/ddxplus_en.lock.json
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

FIGSHARE_API = "https://api.figshare.com/v2"
DDXPLUS_EN_ARTICLE_ID = 22687585  # "DDXPlus Dataset (English)"
EXPECTED_FILES: frozenset[str] = frozenset(
    {
        "release_evidences.json",
        "release_conditions.json",
        "release_train_patients.zip",
        "release_validate_patients.zip",
        "release_test_patients.zip",
    }
)
_CHUNK = 1 << 20
_TIMEOUT = httpx.Timeout(60.0, connect=15.0)


class DataIntegrityError(RuntimeError):
    """A downloaded file does not match its expected checksum, size or lock entry."""


class RemoteFile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    name: str
    size: int
    computed_md5: str
    download_url: str


class LockEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    size: int
    md5: str
    sha256: str


class LockFile(BaseModel):
    source: str
    article_id: int
    files: list[LockEntry]

    def by_name(self) -> dict[str, LockEntry]:
        return {entry.name: entry for entry in self.files}


# --------------------------------------------------------------------------- helpers


def hash_file(path: Path) -> tuple[str, str]:
    """Return ``(md5, sha256)`` hex digests of a file."""
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def list_remote_files(client: httpx.Client, article_id: int) -> list[RemoteFile]:
    response = client.get(f"{FIGSHARE_API}/articles/{article_id}/files")
    response.raise_for_status()
    files = [RemoteFile.model_validate(item) for item in response.json()]
    missing = EXPECTED_FILES - {f.name for f in files}
    if missing:
        raise DataIntegrityError(f"figshare article {article_id} is missing {sorted(missing)}")
    return [f for f in files if f.name in EXPECTED_FILES]


def _entry_for(path: Path) -> LockEntry:
    md5, sha256 = hash_file(path)
    return LockEntry(name=path.name, size=path.stat().st_size, md5=md5, sha256=sha256)


def download_file(client: httpx.Client, remote: RemoteFile, dest_dir: Path) -> LockEntry:
    """Download one file atomically; skip if an identical copy already exists."""
    target = dest_dir / remote.name
    if target.exists():
        existing = _entry_for(target)
        if existing.md5 == remote.computed_md5 and existing.size == remote.size:
            return existing

    partial = target.with_name(target.name + ".part")
    try:
        with client.stream("GET", remote.download_url, follow_redirects=True) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                for chunk in response.iter_bytes(_CHUNK):
                    handle.write(chunk)
        entry = _entry_for(partial)
        if entry.size != remote.size:
            raise DataIntegrityError(f"{remote.name}: size {entry.size} != {remote.size}")
        if entry.md5 != remote.computed_md5:
            raise DataIntegrityError(f"{remote.name}: md5 {entry.md5} != {remote.computed_md5}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return entry.model_copy(update={"name": remote.name})


def verify_against_lock(entries: Iterable[LockEntry], lock: LockFile) -> None:
    expected = lock.by_name()
    actual = {entry.name: entry for entry in entries}
    if set(expected) != set(actual):
        raise DataIntegrityError(
            f"File set differs from lock: expected {sorted(expected)}, got {sorted(actual)}"
        )
    mismatched = [name for name, entry in actual.items() if entry != expected[name]]
    if mismatched:
        raise DataIntegrityError(
            f"Files differ from the committed lock (upstream changed?): {sorted(mismatched)}"
        )


def fetch_ddxplus(
    dest: Path,
    lock_path: Path,
    *,
    write_lock: bool = False,
    client: httpx.Client | None = None,
    article_id: int = DDXPLUS_EN_ARTICLE_ID,
) -> list[LockEntry]:
    """Download DDXPlus into ``dest`` and verify (or create) the lock file."""
    if not write_lock and not lock_path.exists():
        raise FileNotFoundError(
            f"Lock file {lock_path} not found. Run once with --write-lock and commit it."
        )
    dest.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    http = client or httpx.Client(timeout=_TIMEOUT)
    try:
        remote_files = list_remote_files(http, article_id)
        entries = sorted(
            (download_file(http, remote, dest) for remote in remote_files),
            key=lambda entry: entry.name,
        )
    finally:
        if owns_client:
            http.close()

    if write_lock:
        lock = LockFile(source=f"figshare:{article_id}", article_id=article_id, files=entries)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(lock.model_dump_json(indent=2) + "\n", encoding="utf-8")
    else:
        lock = LockFile.model_validate_json(lock_path.read_text(encoding="utf-8"))
        verify_against_lock(entries, lock)
    return entries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--write-lock", action="store_true", help="create/overwrite the lock")
    args = parser.parse_args(argv)
    try:
        entries = fetch_ddxplus(args.dest, args.lock, write_lock=args.write_lock)
    except (DataIntegrityError, FileNotFoundError, httpx.HTTPError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for entry in entries:
        print(f"ok  {entry.name:<32} {entry.size:>12,d} B  sha256={entry.sha256[:16]}...")
    print("Lock written." if args.write_lock else "All files match the committed lock.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
