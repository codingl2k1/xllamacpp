import os
import sys
import json
import time
import base64
import pytest
import requests
import threading
from typing import Dict, Any
from contextlib import closing
from pathlib import Path
from textwrap import dedent
import shutil
import subprocess

import xllamacpp as xlc


def _find_openssl_candidates():
    """Return distinct openssl executables in PATH order (plus /usr/bin on POSIX)."""
    search_dirs = []
    if path_env := os.environ.get("PATH"):
        search_dirs.extend(entry for entry in path_env.split(os.pathsep) if entry)
    if os.name != "nt":
        search_dirs.append("/usr/bin")

    candidates = []
    seen = set()

    def add(executable):
        if not executable:
            return
        real = os.path.normcase(os.path.realpath(executable))
        if real not in seen:
            seen.add(real)
            candidates.append(executable)

    add(shutil.which("openssl"))
    for directory in search_dirs:
        add(shutil.which("openssl", path=directory))
    return candidates


def _generate_self_signed_certificate(tmp_path):
    """Generate a localhost self-signed cert/key pair with an isolated openssl config."""
    candidates = _find_openssl_candidates()
    if not candidates:
        pytest.skip("requires openssl")

    config = tmp_path / "openssl.cnf"
    config.write_text(
        "[req]\n"
        "default_md = sha256\n"
        "distinguished_name = dn\n"
        "prompt = no\n\n"
        "[dn]\n"
        "CN = localhost\n",
        encoding="utf-8",
    )
    certificate, key = tmp_path / "certificate.pem", tmp_path / "key.pem"
    env = {**os.environ, "OPENSSL_CONF": str(config)}
    env.pop("RANDFILE", None)

    errors = []
    for openssl in candidates:
        certificate.unlink(missing_ok=True)
        key.unlink(missing_ok=True)
        result = subprocess.run(
            [
                openssl,
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key),
                "-out",
                str(certificate),
                "-days",
                "1",
                "-config",
                str(config),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0 and certificate.is_file() and key.is_file():
            return certificate, key
        detail = (result.stderr or result.stdout).strip()
        errors.append(f"{openssl} (exit {result.returncode}): {detail}")

    raise RuntimeError(
        "Failed to generate self-signed certificate with openssl:\n" + "\n".join(errors)
    )


def test_generate_self_signed_certificate_falls_back_on_broken_openssl(
    tmp_path, monkeypatch
):
    broken = str(tmp_path / "broken-openssl")
    working = str(tmp_path / "working-openssl")
    monkeypatch.setattr(
        sys.modules[__name__], "_find_openssl_candidates", lambda: [broken, working]
    )
    monkeypatch.setenv("OPENSSL_CONF", str(tmp_path / "missing.cnf"))

    attempts = []

    def fake_run(cmd, env=None, **kwargs):
        attempts.append((cmd, env))
        if cmd[0] == broken:
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="broken openssl"
            )
        Path(cmd[cmd.index("-keyout") + 1]).write_text("KEY", encoding="utf-8")
        Path(cmd[cmd.index("-out") + 1]).write_text("CERT", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    certificate, key = _generate_self_signed_certificate(tmp_path)
    assert certificate.read_text(encoding="utf-8") == "CERT"
    assert key.read_text(encoding="utf-8") == "KEY"
    assert [cmd[0] for cmd, _ in attempts] == [broken, working]
    expected_config = str(tmp_path / "openssl.cnf")
    for cmd, env in attempts:
        assert cmd[cmd.index("-config") + 1] == expected_config
        assert env["OPENSSL_CONF"] == expected_config


def test_https_server_uses_native_ssl_configuration(model_path, tmp_path):
    certificate, key = _generate_self_signed_certificate(tmp_path)
    params = xlc.CommonParams()
    params.model.path = str(Path(model_path) / "stories15M-q4_0.gguf")
    params.port = 0
    params.n_ctx = 128
    params.n_gpu_layers = 0
    params.warmup = False
    params.ssl_file_cert = str(certificate)
    params.ssl_file_key = str(key)
    server = xlc.Server(params)
    assert server.listening_address.startswith("https://")
    with pytest.warns(requests.packages.urllib3.exceptions.InsecureRequestWarning):
        response = requests.get(
            f"{server.listening_address}/health", verify=False, timeout=5
        )
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def wait_for_sleep(server_url, timeout=10.0):
    """Wait for the asynchronous idle check without waking the server."""
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        response = requests.get(f"{server_url}/props", timeout=remaining)
        assert response.status_code == 200
        if response.json()["is_sleeping"]:
            return
        time.sleep(0.1)
    pytest.fail(f"Server did not go to sleep within {timeout} seconds")


def test_tool_task_endpoints_when_tools_enabled(model_path):
    # A subprocess gives native shutdown a deadline while the client stays connected.
    code = dedent('''
        import json
        import sys

        import requests
        import xllamacpp as xlc

        params = xlc.CommonParams()
        params.model.path = sys.argv[1]
        params.port = 0
        params.n_ctx = 128
        params.n_gpu_layers = 0
        params.warmup = False
        params.server_tools = ["read_file"]
        server = xlc.Server(params)
        tasks_url = f"{server.listening_address}/tools/tasks"

        task = {"conv_id": "test", "id": 1}
        assert requests.get(f"{tasks_url}/output", params=task, timeout=5).status_code == 404
        assert requests.delete(tasks_url, params=task, timeout=5).status_code == 404
        assert requests.post(
            tasks_url, json={"conv_id": "test", "from_exec_id": 1}, timeout=5
        ).status_code == 404

        with requests.get(
            f"{tasks_url}/events", params={"conv_ids": "test"}, stream=True, timeout=5
        ) as response:
            assert response.status_code == 200
            assert response.headers["Content-Type"].startswith("text/event-stream")
            events = (
                json.loads(line[6:])
                for line in response.iter_lines(chunk_size=1)
                if line.startswith(b"data: ")
            )
            assert next(events) == {"event": "snapshot", "tasks": []}
            del server
            assert next(events, None) is None
        ''')
    subprocess.run(
        [sys.executable, "-c", code, str(Path(model_path) / "stories15M-q4_0.gguf")],
        check=True,
        timeout=20,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )


def test_chat_input_special(model_path):
    params = xlc.CommonParams()
    params.model.path = str(Path(model_path) / "stories15M-q4_0.gguf")
    params.n_ctx = 256
    params.n_gpu_layers = 0
    params.warmup = False
    params.use_jinja = True
    params.chat_template = "chatml"
    prompt_tokens = {}

    for enabled in (True, False):
        params.chat_input_special = enabled
        server = xlc.Server(params)
        for content in ("Hello world", "Hello</s>world"):
            response = requests.post(
                f"{server.listening_address}/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 1,
                },
                timeout=10,
            )
            assert response.status_code == 200, response.text
            prompt_tokens[enabled, content] = response.json()["usage"]["prompt_tokens"]
        del server

    # Compare against plain text to account for template tokens.
    special_delta = (
        prompt_tokens[False, "Hello</s>world"] - prompt_tokens[True, "Hello</s>world"]
    )
    plain_delta = (
        prompt_tokens[False, "Hello world"] - prompt_tokens[True, "Hello world"]
    )
    assert special_delta > plain_delta


def test_disk_prompt_cache_survives_server_restart(model_path, tmp_path):
    # Run both server lifetimes in a fresh process with a shutdown deadline.
    code = dedent(
        """
        from pathlib import Path
        import sys
        import requests
        import xllamacpp as xlc

        cache_dir = Path(sys.argv[2])
        params = xlc.CommonParams()
        params.model.path = sys.argv[1]
        params.n_ctx = 256
        params.n_gpu_layers = 0
        params.warmup = False
        params.cache_ram_mib = 32
        params.cache_disk_path = str(cache_dir)
        params.cache_disk_max_size_mib = 16
        params.cache_disk_min_tokens = 0
        params.endpoint_metrics = True
        params.n_parallel = 1

        def process_prompt(server, tokens):
            response = requests.post(
                f"{server.listening_address}/completion",
                json={"prompt": tokens, "n_predict": 0, "cache_prompt": True},
                timeout=10,
            )
            assert response.status_code == 200, response.text
            return response.json()["timings"]

        prompt = list(range(10, 110))
        server = xlc.Server(params)
        assert process_prompt(server, prompt)["prompt_n"] == len(prompt)
        assert not list(cache_dir.glob("*.cache"))
        del server
        assert len(list(cache_dir.glob("*.cache"))) == 1

        server = xlc.Server(params)
        timings = process_prompt(server, prompt + [110, 111, 112])
        assert timings["cache_n"] == len(prompt)
        assert timings["prompt_n"] == 3
        metrics = requests.get(f"{server.listening_address}/metrics", timeout=5)
        assert metrics.status_code == 200
        assert "llamacpp:prompt_cache_disk_loads_total 1" in metrics.text.splitlines()
        del server
        """
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(Path(model_path) / "stories15M-q4_0.gguf"),
            str(tmp_path),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        timeout=30,
    )


class TestServerHTTP:
    """Test suite for xllamacpp HTTP server endpoints"""

    @pytest.fixture(scope="class")
    @classmethod
    def server_url(cls):
        """Start HTTP server using xllamacpp.Server and return base URL"""
        # Configure server parameters
        params = xlc.CommonParams()
        params.model.path = os.path.join(
            os.path.dirname(__file__), "../models/Llama-3.2-1B-Instruct-Q8_0.gguf"
        )
        params.n_parallel = 1
        params.n_ctx = 0
        params.kv_unified_per_slot = 256
        params.cpuparams.n_threads = 2
        params.cpuparams_batch.n_threads = 2
        params.endpoint_metrics = True
        params.server_connect_code = "ignored-without-connect"
        params.sleep_idle_seconds = 1  # Set sleep time to 1 second for testing

        # Create server instance - this automatically starts the HTTP server
        server = xlc.Server(params)

        # Wait for server to be ready - default port is likely 8080
        base_url = server.listening_address
        max_wait = 5  # seconds
        wait_interval = 0.5

        for _ in range(int(max_wait / wait_interval)):
            try:
                response = requests.get(f"{base_url}/health", timeout=1)
                if response.status_code == 200:
                    yield base_url
                    break
            except requests.exceptions.RequestException:
                time.sleep(wait_interval)
        else:
            pytest.fail("Server failed to start within timeout period")

        # Server will be automatically cleaned up when the object goes out of scope

    def test_health_endpoints(self, server_url):
        """Test health check endpoints"""
        # Test /health
        response = requests.get(f"{server_url}/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"

        # Test /v1/health
        response = requests.get(f"{server_url}/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"

    def test_models_endpoints(self, server_url):
        """Test model listing endpoints"""
        # Test /models
        response = requests.get(f"{server_url}/models")
        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert len(data["data"]) > 0
        model = data["data"][0]
        assert "id" in model
        assert "object" in model
        assert model["object"] == "model"

        # Test /v1/models
        response = requests.get(f"{server_url}/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert "data" in data

    def test_model_events_replay_sleep_and_wake(self, server_url):
        # Wake first so the replay includes the latest loaded status.
        response = requests.post(
            f"{server_url}/completion",
            json={"prompt": "Hello", "n_predict": 1},
            timeout=10,
        )
        assert response.status_code == 200
        with requests.get(
            f"{server_url}/models/sse", stream=True, timeout=15
        ) as response:
            assert response.status_code == 200
            assert response.headers["Content-Type"].startswith("text/event-stream")
            events = (
                json.loads(line[6:])
                for line in response.iter_lines(chunk_size=1)
                if line.startswith(b"data: ")
            )
            replay = next(events)
            assert replay["event"] == "status_change"
            assert replay["data"]["status"] == "loaded"
            assert replay["model"]

            wait_for_sleep(server_url)
            assert next(events)["data"]["status"] == "sleeping"
            response = requests.post(
                f"{server_url}/completion",
                json={"prompt": "Hello", "n_predict": 1},
                timeout=10,
            )
            assert response.status_code == 200
            statuses = []
            for event in events:
                statuses.append(event["data"]["status"])
                if statuses[-1] == "loaded":
                    break
            assert statuses[-1] == "loaded"

    def test_props_endpoints(self, server_url):
        """Test server properties endpoints"""
        # Test GET /props
        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        data = response.json()
        assert "build_info" in data
        assert "connect_code" not in data

    def test_metrics_endpoint(self, server_url):
        """Test metrics endpoint"""
        response = requests.get(f"{server_url}/metrics")
        assert response.status_code == 200
        # Metrics should be in Prometheus format
        assert "llamacpp:" in response.text

    def test_systemone_rejects_non_decision_model(self, server_url):
        response = requests.post(f"{server_url}/v1/systemone", json={})
        assert response.status_code == 501
        assert response.json()["error"]["type"] == "not_supported_error"

    def test_tts_rejects_non_audio_model(self, server_url):
        response = requests.post(f"{server_url}/tts", json={"input": "Hello"})
        assert response.status_code == 501
        assert response.json()["error"]["type"] == "not_supported_error"

    @pytest.mark.parametrize("path", ["/v1/audio/speech", "/audio/speech"])
    @pytest.mark.parametrize("options", [{}, {"speed": 2.0}])
    def test_speech_rejects_non_audio_model(self, server_url, path, options):
        response = requests.post(
            f"{server_url}{path}", json={"input": "Hello", **options}
        )
        assert response.status_code == 501
        assert response.json()["error"]["type"] == "not_supported_error"

    @pytest.mark.parametrize("path", ["/v1/audio/speech", "/audio/speech"])
    @pytest.mark.parametrize(
        "options",
        [{"response_format": "mp3"}, {"stream_format": "sse"}],
    )
    def test_speech_validates_options(self, server_url, path, options):
        response = requests.post(
            f"{server_url}{path}", json={"input": "Hello", **options}
        )
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "invalid_request_error"

    def test_realtime_rejects_non_audio_model(self, server_url):
        websocket = pytest.importorskip("websocket")
        with closing(
            websocket.create_connection(
                server_url.replace("http://", "ws://") + "/v1/realtime", timeout=5
            )
        ) as connection:
            event = json.loads(connection.recv())
            assert event["type"] == "error"
            assert event["error"]["type"] == "invalid_request_error"
            assert "realtime transcription" in event["error"]["message"]

    def test_completion_endpoints(self, server_url):
        """Test text completion endpoints"""
        completion_data = {
            "prompt": "The capital of France is",
            "max_tokens": 10,
            "temperature": 0.1,
        }

        # Test /v1/completions (OpenAI compatible)
        response = requests.post(f"{server_url}/v1/completions", json=completion_data)
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data

    def test_chat_completion_endpoints(self, server_url):
        """Test chat completion endpoints"""
        chat_data = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            "max_tokens": 10,
            "temperature": 0.1,
        }

        # Test /chat/completions
        response = requests.post(f"{server_url}/chat/completions", json=chat_data)
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data
        assert len(data["choices"]) > 0
        assert "message" in data["choices"][0]
        assert "content" in data["choices"][0]["message"]

        # Test /v1/chat/completions (OpenAI compatible)
        response = requests.post(f"{server_url}/v1/chat/completions", json=chat_data)
        assert response.status_code == 200
        data = response.json()
        assert "choices" in data

    def test_tokenize_endpoints(self, server_url):
        """Test tokenization endpoints"""
        tokenize_data = {"content": "Hello world, how are you?"}

        # Test /tokenize
        response = requests.post(f"{server_url}/tokenize", json=tokenize_data)
        assert response.status_code == 200
        data = response.json()
        assert "tokens" in data

        # Test /detokenize
        detokenize_data = {"tokens": [1, 2, 3, 4, 5]}
        response = requests.post(f"{server_url}/detokenize", json=detokenize_data)
        assert response.status_code == 200
        data = response.json()
        assert "content" in data

    def test_apply_template_endpoint(self, server_url):
        """Test template application endpoint"""
        template_data = {
            "messages": [
                {"role": "system", "content": "You are a test."},
                {"role": "user", "content": "Hi there"},
            ]
        }

        response = requests.post(f"{server_url}/apply-template", json=template_data)
        assert response.status_code == 200
        body = response.json()
        assert "prompt" in body
        assert "You are a test." in body["prompt"]

    def test_slots_endpoints(self, server_url):
        """Test slots management endpoints"""
        # Test GET /slots
        response = requests.get(f"{server_url}/slots")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["n_ctx"] == 256

    def test_resumable_stream_endpoints(self, server_url):
        response = requests.post(
            f"{server_url}/v1/streams/lookup", json={"conversation_ids": []}
        )
        assert response.status_code == 200
        assert response.json() == []

        response = requests.get(
            f"{server_url}/v1/stream", params={"conv_id": "unknown"}
        )
        assert response.status_code == 404

        response = requests.delete(
            f"{server_url}/v1/stream", params={"conv_id": "unknown"}
        )
        assert response.status_code == 204

    def test_disabled_feature_endpoints(self, server_url):
        for method, path in (
            (requests.get, "/cors-proxy"),
            (requests.post, "/cors-proxy"),
            (requests.get, "/tools"),
            (requests.post, "/tools"),
            (requests.get, "/tools/tasks/events"),
            (requests.get, "/tools/tasks/output"),
            (requests.post, "/tools/tasks"),
            (requests.delete, "/tools/tasks"),
        ):
            response = method(f"{server_url}{path}")
            assert response.status_code == 403
            assert response.json()["error"]["type"] == "feature_disabled"

    def test_streaming_completions(self, server_url):
        """Test streaming completion endpoints"""
        completion_data = {
            "prompt": "The capital of France is",
            "max_tokens": 10,
            "stream": True,
        }

        response = requests.post(
            f"{server_url}/completions", json=completion_data, stream=True
        )
        assert response.status_code == 200

        # Read streaming response
        lines = response.iter_lines()
        first_line = next(lines, None)
        assert first_line is not None
        assert first_line.startswith(b"data: ")

    def test_streaming_chat_completions(self, server_url):
        """Test streaming chat completion endpoints"""
        chat_data = {
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "max_tokens": 10,
            "stream": True,
        }

        response = requests.post(
            f"{server_url}/chat/completions", json=chat_data, stream=True
        )
        assert response.status_code == 200

        # Read streaming response
        lines = response.iter_lines()
        first_line = next(lines, None)
        assert first_line is not None
        assert first_line.startswith(b"data: ")

    def test_error_handling(self, server_url):
        """Test error handling for invalid requests"""
        # Test invalid JSON
        response = requests.post(
            f"{server_url}/completions",
            data="invalid json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["code"] == 400
        assert error["type"] == "invalid_request_error"

        # Test missing required fields
        response = requests.post(f"{server_url}/completions", json={})
        assert response.status_code in [400, 422]

        # Test invalid endpoint
        response = requests.get(f"{server_url}/invalid_endpoint")
        assert response.status_code == 404

    def test_concurrent_requests(self, server_url):
        """Test handling of concurrent requests"""
        import concurrent.futures

        def make_request():
            response = requests.get(f"{server_url}/health")
            return response.status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(10)]
            results = [future.result() for future in futures]

        # All requests should succeed
        assert all(status == 200 for status in results)

    def test_server_sleep(self, server_url):
        """Test server sleep functionality with sleep_idle_seconds parameter.

        This test verifies that:
        1. Server goes to sleep after idle time
        2. Health and props endpoints remain responsive during sleep
        3. Server reports is_sleeping=True when asleep
        4. Generation request wakes up the server
        5. Server reports is_sleeping=False when awake

        Based on: thirdparty/llama.cpp/tools/server/tests/unit/test_sleep.py
        """
        # Wait until the server's idle check has put it to sleep.
        wait_for_sleep(server_url)

        # Make sure these endpoints are still responsive after sleep
        response = requests.get(f"{server_url}/health")
        assert response.status_code == 200

        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        assert response.json()["is_sleeping"] == True

        # Make a generation request to wake up the server
        response = requests.post(
            f"{server_url}/completion",
            json={
                "n_predict": 1,
                "prompt": "Hello",
            },
        )
        assert response.status_code == 200

        # It should no longer be sleeping
        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        assert response.json()["is_sleeping"] == False

    def test_server_sleep_python_api_wake(self, server_url):
        """Test that Python API methods can wake up the server from sleep.

        This test verifies that:
        1. Server goes to sleep after idle time
        2. Python API methods (handle_completions) can wake up the server
        3. Server reports is_sleeping=False after Python API call
        """
        wait_for_sleep(server_url)

        # Verify server is sleeping
        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        assert response.json()["is_sleeping"] == True

        # Now use the same server instance (via HTTP) to wake it up
        # Make a completion request via HTTP to wake up the server
        response = requests.post(
            f"{server_url}/completion",
            json={
                "n_predict": 1,
                "prompt": "Hello",
            },
        )
        assert response.status_code == 200

        # Verify server is now awake
        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        assert response.json()["is_sleeping"] == False

        # Wait for server to go to sleep again
        wait_for_sleep(server_url)

        # Verify server is sleeping again
        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        assert response.json()["is_sleeping"] == True

        # Now test that we can also wake it up via chat completion
        response = requests.post(
            f"{server_url}/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 1,
            },
        )
        assert response.status_code == 200

        # Verify server is awake again
        response = requests.get(f"{server_url}/props")
        assert response.status_code == 200
        assert response.json()["is_sleeping"] == False


# Test with embedding model
class TestServerHTTPEmbedding:
    """Test suite for embedding-specific HTTP endpoints"""

    @pytest.fixture(scope="class")
    @classmethod
    def embedding_server_url(cls):
        """Start HTTP server using xllamacpp.Server with embedding model"""
        # Configure server parameters for embedding model
        params = xlc.CommonParams()
        params.model.path = os.path.join(
            os.path.dirname(__file__), "../models/Qwen3-Embedding-0.6B-Q8_0.gguf"
        )
        params.embedding = True
        params.n_predict = -1
        params.n_ctx = 512
        params.n_batch = 128
        params.n_ubatch = 128
        params.cpuparams.n_threads = 2
        params.cpuparams_batch.n_threads = 2
        params.pooling_type = xlc.llama_pooling_type.LLAMA_POOLING_TYPE_LAST

        # Create server instance - this automatically starts the HTTP server
        server = xlc.Server(params)

        # Wait for server to be ready - use different port to avoid conflicts
        base_url = server.listening_address
        max_wait = 5
        wait_interval = 0.5

        for _ in range(int(max_wait / wait_interval)):
            try:
                response = requests.get(f"{base_url}/health", timeout=1)
                if response.status_code == 200:
                    yield base_url
                    break
            except requests.exceptions.RequestException:
                time.sleep(wait_interval)
        else:
            pytest.fail("Embedding server failed to start within timeout period")

        # Server will be automatically cleaned up when the object goes out of scope

    def test_embedding_model_specific(self, embedding_server_url):
        """Test embedding-specific functionality"""
        embedding_data = {
            "input": [
                "I believe the meaning of life is",
                "This is a test",
                "This is another test",
            ]
        }

        response = requests.post(
            f"{embedding_server_url}/v1/embeddings", json=embedding_data
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["data"]) == 3

        # Check embedding dimensions (should be consistent)
        first_embedding = data["data"][0]["embedding"]
        assert len(first_embedding) > 0

        for item in data["data"]:
            assert len(item["embedding"]) == len(first_embedding)


# Test with rerank model
class TestServerHTTPRerank:
    """Test suite for rerank-specific HTTP endpoints"""

    @pytest.fixture(scope="class")
    @classmethod
    def rerank_server_url(cls):
        """Start HTTP server using xllamacpp.Server with rerank model"""
        # Configure server parameters for rerank model
        params = xlc.CommonParams()
        params.model.path = os.path.join(
            os.path.dirname(__file__), "../models/bge-reranker-v2-m3-Q2_K.gguf"
        )
        params.embedding = True
        params.n_predict = -1
        params.n_ctx = 512
        params.n_batch = 128
        params.n_ubatch = 128
        params.cpuparams.n_threads = 2
        params.cpuparams_batch.n_threads = 2
        params.pooling_type = xlc.llama_pooling_type.LLAMA_POOLING_TYPE_RANK

        # Create server instance - this automatically starts the HTTP server
        server = xlc.Server(params)

        # Wait for server to be ready - use different port to avoid conflicts
        base_url = server.listening_address
        max_wait = 5
        wait_interval = 0.5

        for _ in range(int(max_wait / wait_interval)):
            try:
                response = requests.get(f"{base_url}/health", timeout=1)
                if response.status_code == 200:
                    yield base_url
                    break
            except requests.exceptions.RequestException:
                time.sleep(wait_interval)
        else:
            pytest.fail("Rerank server failed to start within timeout period")

        # Server will be automatically cleaned up when the object goes out of scope

    def test_rerank_model_specific(self, rerank_server_url):
        """Test rerank-specific functionality"""
        TEST_DOCUMENTS = [
            "A machine is a physical system that uses power to apply forces and control movement to perform an action. The term is commonly applied to artificial devices, such as those employing engines or motors, but also to natural biological macromolecules, such as molecular machines.",
            "Learning is the process of acquiring new understanding, knowledge, behaviors, skills, values, attitudes, and preferences. The ability to learn is possessed by humans, non-human animals, and some machines; there is also evidence for some kind of learning in certain plants.",
            "Machine learning is a field of study in artificial intelligence concerned with the development and study of statistical algorithms that can learn from data and generalize to unseen data, and thus perform tasks without explicit instructions.",
            "Paris, capitale de la France, est une grande ville européenne et un centre mondial de l'art, de la mode, de la gastronomie et de la culture. Son paysage urbain du XIXe siècle est traversé par de larges boulevards et la Seine.",
        ]

        response = requests.post(
            f"{rerank_server_url}/rerank",
            json={
                "query": "Machine learning is",
                "documents": TEST_DOCUMENTS,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body["results"]) == 4

        most_relevant = body["results"][0]
        least_relevant = body["results"][0]
        for doc in body["results"]:
            if doc["relevance_score"] > most_relevant["relevance_score"]:
                most_relevant = doc
            if doc["relevance_score"] < least_relevant["relevance_score"]:
                least_relevant = doc

        assert most_relevant["relevance_score"] > least_relevant["relevance_score"]
        assert most_relevant["index"] == 2
        assert least_relevant["index"] == 3
