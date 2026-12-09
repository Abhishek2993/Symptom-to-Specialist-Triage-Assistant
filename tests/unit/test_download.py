from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest

from triage.data.download import (
    EXPECTED_FILES,
    FIGSHARE_API,
    DataIntegrityError,
    LockFile,
    fetch_ddxplus,
    main,
)

ARTICLE = 1234
CONTENT = {name: f"content of {name}\n".encode() for name in sorted(EXPECTED_FILES)}


def _transport(
    content: dict[str, bytes], *, advertised_md5: dict[str, str] | None = None
) -> tuple[httpx.MockTransport, list[str]]:
    calls: list[str] = []
    advertised = advertised_md5 or {}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if str(request.url) == f"{FIGSHARE_API}/articles/{ARTICLE}/files":
            listing = [
                {
                    "id": index,
                    "name": name,
                    "size": len(data),
                    "computed_md5": advertised.get(name, hashlib.md5(data).hexdigest()),  # noqa: S324
                    "download_url": f"https://files.example/{index}",
                }
                for index, (name, data) in enumerate(sorted(content.items()))
            ]
            return httpx.Response(200, json=listing)
        index = int(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(200, content=sorted(content.items())[index][1])

    return httpx.MockTransport(handler), calls


def _client(transport: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=transport)


def test_write_then_verify_lock(tmp_path: Path) -> None:
    transport, _ = _transport(CONTENT)
    lock_path = tmp_path / "lock.json"
    dest = tmp_path / "data"

    entries = fetch_ddxplus(
        dest, lock_path, write_lock=True, client=_client(transport), article_id=ARTICLE
    )
    assert {e.name for e in entries} == EXPECTED_FILES
    assert all((dest / name).read_bytes() == data for name, data in CONTENT.items())
    assert not list(dest.glob("*.part"))
    lock = LockFile.model_validate_json(lock_path.read_text())
    assert lock.article_id == ARTICLE
    assert (
        lock.by_name()["release_conditions.json"].sha256
        == hashlib.sha256(CONTENT["release_conditions.json"]).hexdigest()
    )

    # Second run verifies against the lock and skips re-downloading identical files.
    transport, calls = _transport(CONTENT)
    fetch_ddxplus(dest, lock_path, client=_client(transport), article_id=ARTICLE)
    assert calls == [f"/v2/articles/{ARTICLE}/files"]


def test_upstream_change_is_detected(tmp_path: Path) -> None:
    lock_path = tmp_path / "lock.json"
    transport, _ = _transport(CONTENT)
    fetch_ddxplus(
        tmp_path / "a", lock_path, write_lock=True, client=_client(transport), article_id=ARTICLE
    )

    changed = dict(CONTENT, **{"release_test_patients.zip": b"different bytes"})
    transport, _ = _transport(changed)
    with pytest.raises(DataIntegrityError, match=r"release_test_patients\.zip"):
        fetch_ddxplus(tmp_path / "b", lock_path, client=_client(transport), article_id=ARTICLE)


def test_md5_mismatch_aborts_and_leaves_no_file(tmp_path: Path) -> None:
    bad = {"release_evidences.json": "0" * 32}
    transport, _ = _transport(CONTENT, advertised_md5=bad)
    dest = tmp_path / "data"
    with pytest.raises(DataIntegrityError, match="md5"):
        fetch_ddxplus(
            dest,
            tmp_path / "l.json",
            write_lock=True,
            client=_client(transport),
            article_id=ARTICLE,
        )
    assert not (dest / "release_evidences.json").exists()
    assert not list(dest.glob("*.part"))


def test_missing_remote_file(tmp_path: Path) -> None:
    partial = {k: v for k, v in CONTENT.items() if k != "release_train_patients.zip"}
    transport, _ = _transport(partial)
    with pytest.raises(DataIntegrityError, match="missing"):
        fetch_ddxplus(
            tmp_path,
            tmp_path / "l.json",
            write_lock=True,
            client=_client(transport),
            article_id=ARTICLE,
        )


def test_missing_lock_requires_explicit_write(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--write-lock"):
        fetch_ddxplus(tmp_path / "d", tmp_path / "absent.json")


def test_cli_reports_missing_lock(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--dest", str(tmp_path / "d"), "--lock", str(tmp_path / "absent.json")])
    assert code == 1
    assert "--write-lock" in capsys.readouterr().err
