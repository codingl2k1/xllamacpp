"""Unit tests for scripts/download_models.py."""

import hashlib
import http.client
import importlib.util
import io
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "download_models", ROOT / "scripts" / "download_models.py"
)
dm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dm
spec.loader.exec_module(dm)


class _FakeResponse:
    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        url: str = "https://example.test/file.gguf",
    ):
        self._stream = io.BytesIO(body)
        self.status = status
        self.headers = headers or {}
        self.url = url

    def read(self, amt: int = -1) -> bytes:
        return self._stream.read(amt)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_single_connection_truncated_body_raises_incomplete_read(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "REQUEST_START_DELAY", 0.0)
    dest = tmp_path / "model.gguf"

    # Server advertises 100 bytes, but closes connection after 40 bytes.
    monkeypatch.setattr(
        dm.urllib.request,
        "urlopen",
        lambda req, timeout=300: _FakeResponse(
            b"x" * 40, headers={"Content-Length": "100"}
        ),
    )

    with pytest.raises(http.client.IncompleteRead):
        dm.download_single_connection("https://example.test/model.gguf", dest)

    assert not dest.exists()


def test_download_chunk_rejects_non_206_and_short_read(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "REQUEST_START_DELAY", 0.0)
    dest = tmp_path / "chunk.bin"
    fd = os.open(str(dest), os.O_CREAT | os.O_RDWR | os.O_TRUNC)
    lock = threading.Lock()
    try:
        os.ftruncate(fd, 100)

        # Non-206 response must fail instead of writing full body at an offset.
        monkeypatch.setattr(
            dm.urllib.request,
            "urlopen",
            lambda req, timeout=300: _FakeResponse(b"a" * 50, status=200),
        )
        with pytest.raises(RuntimeError, match="Expected HTTP 206"):
            dm.download_chunk("https://example.test/file", 0, 49, fd, lock)

        # Short 206 read must raise IncompleteRead.
        monkeypatch.setattr(
            dm.urllib.request,
            "urlopen",
            lambda req, timeout=300: _FakeResponse(b"a" * 20, status=206),
        )
        with pytest.raises(http.client.IncompleteRead):
            dm.download_chunk("https://example.test/file", 0, 49, fd, lock)
    finally:
        os.close(fd)


def test_get_file_info_falls_back_to_range_probe(monkeypatch):
    monkeypatch.setattr(dm, "REQUEST_START_DELAY", 0.0)

    def fake_urlopen(req, timeout=30):
        if req.get_method() == "HEAD":
            # ModelScope-like HEAD: 200 OK without Content-Length or Accept-Ranges.
            return _FakeResponse(b"", status=200, headers={}, url=req.full_url)
        assert req.get_header("Range") == "bytes=0-0"
        return _FakeResponse(
            b"G",
            status=206,
            headers={"Content-Range": "bytes 0-0/366467488"},
            url="https://cdn.example.test/object",
        )

    monkeypatch.setattr(dm.urllib.request, "urlopen", fake_urlopen)
    assert dm.get_file_info("https://example.test/model.gguf") == (
        "https://cdn.example.test/object",
        366467488,
    )


def test_download_one_retries_on_transient_sha256_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(dm, "REQUEST_START_DELAY", 0.0)
    monkeypatch.setattr(dm, "NETWORK_ERROR_BASE_SLEEP", 0.0)
    monkeypatch.setattr(dm, "MAX_HTTP_RETRIES", 2)

    good = b"valid-model-content"
    expected_sha = hashlib.sha256(good).hexdigest()
    attempts = 0

    def fake_download_file(url, dest, num_chunks, chunk_pool, cancel_event=None):
        nonlocal attempts
        attempts += 1
        dest.write_bytes(b"corrupted" if attempts == 1 else good)

    monkeypatch.setattr(dm, "download_file", fake_download_file)

    with ThreadPoolExecutor(max_workers=2) as chunk_pool:
        msg = dm.download_one(
            "test.gguf", "https://example.test/test.gguf", expected_sha, chunk_pool
        )

    assert attempts == 2
    assert "[ok] test.gguf downloaded and verified" in msg
    assert (tmp_path / "test.gguf").read_bytes() == good


def test_main_failure_cancels_remaining_without_shutdown_error(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(dm, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(dm, "REQUEST_START_DELAY", 0.0)
    monkeypatch.setattr(dm, "NETWORK_ERROR_BASE_SLEEP", 0.01)
    monkeypatch.setattr(dm, "MAX_HTTP_RETRIES", 1)
    monkeypatch.setattr(dm, "MAX_CONCURRENT_FILES", 1)
    monkeypatch.setattr(dm, "READ_CHUNK_SIZE", 4)
    monkeypatch.setattr(dm, "CHUNKS_PER_FILE", 2)

    good_body = b"0123456789abcdef"
    good_sha = hashlib.sha256(good_body).hexdigest()
    monkeypatch.setattr(
        dm,
        "MODELS",
        [
            ("bad.gguf", "https://example.test/bad.gguf", "0" * 64),
            ("next.gguf", "https://example.test/next.gguf", good_sha),
        ],
    )

    def fake_urlopen(req, timeout=30):
        if req.get_method() == "HEAD":
            return _FakeResponse(
                b"",
                status=200,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(len(good_body)),
                },
                url=req.full_url,
            )
        if "next.gguf" in req.full_url:
            # Give the main thread a moment to process bad.gguf's failure.
            time.sleep(0.05)
        range_hdr = req.get_header("Range")
        if range_hdr:
            start, end = (int(x) for x in range_hdr.removeprefix("bytes=").split("-"))
            return _FakeResponse(good_body[start : end + 1], status=206)
        return _FakeResponse(
            good_body, status=200, headers={"Content-Length": str(len(good_body))}
        )

    monkeypatch.setattr(dm.urllib.request, "urlopen", fake_urlopen)

    rc = dm.main()
    captured = capsys.readouterr()

    assert rc == 1
    assert "SHA256 mismatch after download" in captured.err
    assert "cannot schedule new futures after shutdown" not in captured.out
    assert "cannot schedule new futures after shutdown" not in captured.err
    assert not (tmp_path / "bad.gguf").exists()
