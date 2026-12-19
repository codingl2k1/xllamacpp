"""Exercise the native retry controller without exhausting real GPU memory."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from textwrap import dedent

import pytest

import xllamacpp as xlc


@pytest.mark.parametrize(
    "margins,error",
    [
        ([], ValueError),
        ((), ValueError),
        ([0], ValueError),
        ([-1], ValueError),
        ([2, 2], ValueError),
        ([2, 1], ValueError),
        ([True], TypeError),
        ([1.5], TypeError),
        (["256 MiB"], TypeError),
        ([2 * sys.maxsize + 2], ValueError),
        (True, TypeError),
        (False, TypeError),
        (3, TypeError),
        ({}, TypeError),
        ("1024", TypeError),
        ("automatic", TypeError),
        (iter([1, 2]), TypeError),
    ],
)
def test_server_rejects_invalid_retry_margins(margins, error):
    with pytest.raises(error):
        xlc.Server(xlc.CommonParams(), fit_retry_margins_bytes=margins)


@pytest.fixture(scope="module")
def startup_checks(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    if not compiler:
        pytest.skip("native retry checks require a C++ compiler")
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path_factory.mktemp("startup") / "startup-checks"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I" + str(root / "src/xllamacpp"),
            str(root / "tests/native/server_startup.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return binary


@pytest.mark.parametrize(
    "scenario",
    ["classification", "retry", "adaptive", "adaptive_failures", "failures", "margin"],
)
def test_native_startup_policy(startup_checks, scenario):
    subprocess.run([str(startup_checks), scenario], check=True, timeout=10)


@pytest.mark.parametrize(
    "margins", ["default", None, "auto", (256 << 20, 512 << 20), [256 << 20, 512 << 20]]
)
def test_invalid_model_diagnostics(tmp_path, margins):
    params = xlc.CommonParams()
    # A filename that mentions OOM must not trigger allocation classification.
    params.model.path = str(tmp_path / "out of memory.gguf")
    params.port = 0
    params.n_ctx = 128
    params.n_parallel = 1
    params.warmup = False
    params.verbosity = 0
    with pytest.raises(RuntimeError) as error:
        if margins == "default":
            xlc.Server(params)
        else:
            xlc.Server(params, fit_retry_margins_bytes=margins)
    message = str(error.value)
    assert "after 1 attempt(s)" in message
    assert "model loading" in message
    assert "out of memory.gguf" in message
    assert "failed to load model" in message


def test_server_rejects_malformed_default_json_schema(model_path):
    params = xlc.CommonParams()
    params.model.path = str(Path(model_path) / "stories15M-q4_0.gguf")
    params.port = 0
    params.n_ctx = 128
    params.n_gpu_layers = 0
    params.warmup = False
    params.sampling.json_schema = "{"

    with pytest.raises(
        RuntimeError, match=r"model parameters: params\.sampling\.json_schema must contain valid JSON"
    ):
        xlc.Server(params)


@pytest.mark.parametrize(
    "field,error",
    [
        ("service_sock", "service-sock needs router mode"),
        (
            "chat_input_special",
            "no-chat-input-special is not compatible with --no-jinja",
        ),
        ("cache_disk_path", "cache_disk_path is not a directory"),
        ("hostnames", "no HTTP listening addresses configured"),
    ],
)
def test_server_rejects_invalid_configuration(model_path, tmp_path, field, error):
    params = xlc.CommonParams()
    params.model.path = str(Path(model_path) / "stories15M-q4_0.gguf")
    params.n_ctx = 128
    params.n_gpu_layers = 0
    params.warmup = False
    if field == "chat_input_special":
        params.chat_input_special = False
        params.use_jinja = False
    elif field == "hostnames":
        params.hostnames = []
    else:
        setattr(params, field, str(tmp_path / "missing"))

    with pytest.raises(RuntimeError, match=error):
        xlc.Server(params)

    # Failed startup must release the HTTP and streaming subsystems.
    setattr(params, field, getattr(xlc.CommonParams(), field))
    params.use_jinja = True
    server = xlc.Server(params)
    assert server.startup_attempts == 1
    assert server.listening_address.startswith("http://127.0.0.1:")


def test_encoder_decoder_model_slot_preparation(tmp_path):
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "encoder-decoder.gguf"
    # Only model metadata is needed to test the slot adjustment before loading.
    writer = gguf.GGUFWriter(str(path), arch="t5")
    writer.add_uint32("t5.decoder_start_token_id", 0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    code = dedent(
        """
        import sys
        import xllamacpp as xlc

        params = xlc.CommonParams()
        params.model.path = sys.argv[1]
        params.n_parallel = 4
        params.n_gpu_layers = 0
        params.fit_params = False
        params.warmup = False
        try:
            xlc.Server(params)
        except RuntimeError as error:
            assert "model loading" in str(error)
        else:
            raise AssertionError("metadata-only GGUF should fail model loading")
        """
    )
    process = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert "encoder-decoder model, using n_parallel = 1" in process.stderr


@pytest.mark.parametrize("container", [tuple, list, None])
def test_retry_preserves_explicit_settings(model_path, container):
    params = xlc.CommonParams()
    params.model.path = str(Path(model_path) / "stories15M-q4_0.gguf")
    params.port = 0
    params.n_ctx = 128
    params.n_parallel = 1
    params.n_gpu_layers = 0
    params.tensor_split = [1.0] + [0.0] * 127
    params.warmup = False
    before = (
        params.n_ctx,
        params.n_gpu_layers,
        params.tensor_split,
        params.fit_params_target,
    )
    margins = container((256 << 20, 512 << 20)) if container else "auto"
    server = xlc.Server(params, fit_retry_margins_bytes=margins)
    assert server.startup_attempts == 1
    assert server.listening_address.startswith("http://127.0.0.1:")
    assert (
        params.n_ctx,
        params.n_gpu_layers,
        params.tensor_split,
        params.fit_params_target,
    ) == before
    assert margins == (container((256 << 20, 512 << 20)) if container else "auto")


@pytest.mark.parametrize("mode", ["default", "auto", None])
def test_auto_retry_first_load_success(model_path, mode):
    params = xlc.CommonParams()
    params.model.path = str(Path(model_path) / "stories15M-q4_0.gguf")
    params.port = 0
    params.n_ctx = 128
    params.n_parallel = 1
    params.warmup = False
    params.verbosity = 0
    margins = params.fit_params_target
    if mode == "default":
        server = xlc.Server(params)
    else:
        server = xlc.Server(params, fit_retry_margins_bytes=mode)
    assert server.startup_attempts == 1
    assert server.listening_address.startswith("http://127.0.0.1:")
    assert params.fit_params_target == margins
    assert params.n_gpu_layers == -1


@pytest.mark.parametrize("margins", [None, "auto"])
def test_immediate_shutdown_after_startup(model_path, margins):
    # A successful constructor must wait for the task loop to start; otherwise
    # its initialization can overwrite an immediate terminate() request.
    script = """
import json
import sys
import xllamacpp as xlc

params = xlc.CommonParams()
params.model.path = sys.argv[1]
params.port = 0
params.n_ctx = 128
params.n_parallel = 1
params.n_gpu_layers = 0
params.cpuparams.n_threads = 2
params.cpuparams_batch.n_threads = 2
params.warmup = False
params.verbosity = 0
# Readiness must work even with both diagnostic HTTP endpoints disabled.
params.endpoint_metrics = False
params.endpoint_slots = False
for _ in range(20):
    server = xlc.Server(params, fit_retry_margins_bytes=json.loads(sys.argv[2]))
    del server
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(model_path) / "stories15M-q4_0.gguf"),
            json.dumps(margins),
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_shutdown_with_model_events_connected(model_path):
    script = """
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
params.verbosity = 0
for _ in range(3):
    server = xlc.Server(params)
    with requests.get(server.listening_address + '/models/sse', stream=True, timeout=5) as response:
        assert response.status_code == 200
        lines = response.iter_lines(chunk_size=1)
        event = json.loads(next(lines)[6:])
        assert event['data']['status'] == 'loaded'
        assert 'info' in event['data']
        assert 'memory' in event['data']
        del server
        assert list(lines) == [b'']
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(model_path) / "stories15M-q4_0.gguf")],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
