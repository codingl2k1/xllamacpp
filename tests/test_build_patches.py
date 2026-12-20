"""Unit tests for the llama.cpp build helpers in scripts/build.py.

The wheel build applies hotfix patches from patches/llama.cpp/*.patch to the
vendored submodule before the CMake build and reverts them right after, so
the submodule working tree stays pristine. These tests exercise that logic
against a throwaway git repository instead of the real submodule.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent

spec = importlib.util.spec_from_file_location(
    "xllamacpp_scripts_build", ROOT / "scripts" / "build.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def run_git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    )


@pytest.fixture
def fake_llamacpp(tmp_path, monkeypatch):
    """A throwaway git repo standing in for the llama.cpp submodule.

    The patch file is authored the same way as the real one: edit, git diff,
    revert.
    """
    proj = tmp_path / "llama.cpp"
    proj.mkdir()
    run_git(proj, "init")
    target = proj / "ggml-metal-device.m"
    target.write_text("line one\nline two\n")
    run_git(proj, "add", ".")
    run_git(
        proj,
        "-c",
        "user.email=test@example.com",
        "-c",
        "user.name=test",
        "commit",
        "-m",
        "init",
    )

    target.write_text("line one\nline two patched\n")
    patch_dir = tmp_path / "patches" / "llama.cpp"
    patch_dir.mkdir(parents=True)
    patch_file = patch_dir / "0001-test.patch"
    patch_file.write_text(run_git(proj, "diff").stdout)
    run_git(proj, "checkout", "--", ".")

    monkeypatch.setattr(build, "PROJECT", proj)
    monkeypatch.setattr(build, "PATCH_DIR", patch_dir)
    return proj, target, patch_file


def git_is_clean(proj: Path) -> bool:
    return run_git(proj, "status", "--porcelain").stdout == ""


def test_no_patch_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "PATCH_DIR", tmp_path / "does-not-exist")
    assert build.llamacpp_patches() == []


def test_apply_then_revert_leaves_tree_clean(fake_llamacpp):
    proj, target, patch_file = fake_llamacpp

    patches = build.llamacpp_patches()
    assert patches == [patch_file]

    applied = build.apply_llamacpp_patches(patches)
    assert applied == [patch_file]
    assert target.read_text() == "line one\nline two patched\n"

    build.revert_llamacpp_patches(applied)
    assert target.read_text() == "line one\nline two\n"
    assert git_is_clean(proj)


def test_apply_is_idempotent(fake_llamacpp):
    proj, target, patch_file = fake_llamacpp

    applied_first = build.apply_llamacpp_patches(build.llamacpp_patches())
    assert applied_first == [patch_file]

    # second build against an already-patched tree: skipped, not reverted
    applied_second = build.apply_llamacpp_patches(build.llamacpp_patches())
    assert applied_second == []
    assert target.read_text() == "line one\nline two patched\n"

    build.revert_llamacpp_patches(applied_first)
    assert git_is_clean(proj)


def test_revert_only_what_was_applied(fake_llamacpp):
    proj, target, patch_file = fake_llamacpp

    build.apply_llamacpp_patches(build.llamacpp_patches())
    # simulate an interrupted build: patch left applied, next build skips it
    applied = build.apply_llamacpp_patches(build.llamacpp_patches())
    build.revert_llamacpp_patches(applied)
    # nothing was applied by this run, so nothing is reverted either
    assert target.read_text() == "line one\nline two patched\n"


def test_inapplicable_patch_fails_loudly(fake_llamacpp, tmp_path):
    proj, target, patch_file = fake_llamacpp
    patch_file.write_text(
        "diff --git a/ggml-metal-device.m b/ggml-metal-device.m\n"
        "--- a/ggml-metal-device.m\n"
        "+++ b/ggml-metal-device.m\n"
        "@@ -1,2 +1,2 @@\n"
        "-this content does not exist\n"
        "-neither does this\n"
        "+garbage\n"
        "+patch\n"
    )
    with pytest.raises(subprocess.CalledProcessError):
        build.apply_llamacpp_patches(build.llamacpp_patches())


def test_hip_compiler_finds_hipconfig_below_rocm_path(tmp_path, monkeypatch):
    rocm_path = tmp_path / "rocm"
    hipconfig = rocm_path / "bin" / "hipconfig"
    hipconfig.parent.mkdir(parents=True)
    hipconfig.touch()
    clang = rocm_path / "lib" / "llvm" / "bin" / "clang"
    clang.parent.mkdir(parents=True)
    clang.touch()

    monkeypatch.delenv("CMAKE_HIP_COMPILER", raising=False)
    monkeypatch.setenv("ROCM_PATH", str(rocm_path))
    monkeypatch.setattr(build.shutil, "which", lambda name: None)

    def check_output(command, **kwargs):
        assert command == [str(hipconfig), "-l"]
        return f"{clang.parent}\n"

    monkeypatch.setattr(build.subprocess, "check_output", check_output)

    assert build.hip_compiler() == str(clang)


def test_hip_compiler_honors_explicit_cmake_compiler(monkeypatch):
    compiler = "/configured/rocm/bin/clang"
    monkeypatch.setenv("CMAKE_HIP_COMPILER", compiler)

    def unexpected_probe(*args, **kwargs):
        pytest.fail("explicit compiler path should not be probed")

    monkeypatch.setattr(build.shutil, "which", unexpected_probe)
    monkeypatch.setattr(build.subprocess, "check_output", unexpected_probe)

    assert build.hip_compiler() == compiler


def test_hip_compiler_falls_back_to_packaged_llvm_layout(tmp_path, monkeypatch):
    rocm_path = tmp_path / "rocm"
    clang = rocm_path / "llvm" / "bin" / "clang++"
    clang.parent.mkdir(parents=True)
    clang.touch()

    monkeypatch.delenv("CMAKE_HIP_COMPILER", raising=False)
    monkeypatch.setenv("ROCM_PATH", str(rocm_path))
    monkeypatch.setattr(build.shutil, "which", lambda name: None)

    def missing_hipconfig(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(build.subprocess, "check_output", missing_hipconfig)

    assert build.hip_compiler() == str(clang)


def test_hip_build_passes_rocm_root_to_cmake(tmp_path, monkeypatch):
    project = tmp_path / "llama.cpp"
    project.mkdir()
    rocm_path = tmp_path / "rocm-6.4.1"
    compiler = rocm_path / "lib" / "llvm" / "bin" / "clang"
    hip_lang_config = (
        rocm_path / "lib" / "cmake" / "hip-lang" / "hip-lang-config.cmake"
    )
    hip_lang_config.parent.mkdir(parents=True)
    hip_lang_config.touch()
    commands = []

    monkeypatch.setattr(build, "PROJECT", project)
    monkeypatch.setattr(build, "PREFIX", tmp_path / "prefix")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build, "llamacpp_patches", lambda: [])
    monkeypatch.setattr(build, "run", lambda command, cwd: commands.append(command))
    monkeypatch.setattr(build, "rocm_root_candidates", lambda: [rocm_path, tmp_path / "other-rocm"])
    monkeypatch.delenv("XLLAMACPP_BUILD_CUDA", raising=False)
    monkeypatch.setenv("XLLAMACPP_BUILD_HIP", "1")
    monkeypatch.setenv("ROCM_PATH", str(rocm_path))
    monkeypatch.setenv("CMAKE_HIP_COMPILER", str(compiler))

    build.build_llamacpp()

    configure_command = commands[0]
    assert f"-DCMAKE_HIP_COMPILER={compiler}" in configure_command
    assert f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm_path}" in configure_command
    # Pinning the lib directory skips CMake's own hip-lang prefix probe and
    # points hip-lang_DIR straight at the package. Patching the root alone is
    # not enough.
    assert (
        f"-DCMAKE_HIP_COMPILER_ROCM_LIB={rocm_path / 'lib'}" in configure_command
    )


def test_hip_build_uses_ci_verified_lib_without_reprobing(tmp_path, monkeypatch):
    project = tmp_path / "llama.cpp"
    project.mkdir()
    rocm_path = tmp_path / "rocm-6.4.1"
    compiler = rocm_path / "lib" / "llvm" / "bin" / "clang"
    commands = []

    monkeypatch.setattr(build, "PROJECT", project)
    monkeypatch.setattr(build, "PREFIX", tmp_path / "prefix")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build, "llamacpp_patches", lambda: [])
    monkeypatch.setattr(build, "run", lambda command, cwd: commands.append(command))
    monkeypatch.setattr(
        build, "rocm_root", lambda: pytest.fail("explicit SDK path must not be reprobed")
    )
    monkeypatch.delenv("XLLAMACPP_BUILD_CUDA", raising=False)
    monkeypatch.setenv("XLLAMACPP_BUILD_HIP", "1")
    monkeypatch.setenv("ROCM_PATH", str(rocm_path))
    monkeypatch.setenv("CMAKE_HIP_COMPILER", str(compiler))
    monkeypatch.setenv("CMAKE_HIP_COMPILER_ROCM_LIB", str(rocm_path / "lib"))

    build.build_llamacpp()

    assert f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm_path}" in commands[0]
    assert f"-DCMAKE_HIP_COMPILER_ROCM_LIB={rocm_path / 'lib'}" in commands[0]


def test_hip_build_passes_configured_root_when_python_probe_fails(tmp_path, monkeypatch):
    project = tmp_path / "llama.cpp"
    project.mkdir()
    rocm_path = tmp_path / "rocm-6.4.1"
    compiler = rocm_path / "lib" / "llvm" / "bin" / "clang"
    commands = []

    monkeypatch.setattr(build, "PROJECT", project)
    monkeypatch.setattr(build, "PREFIX", tmp_path / "prefix")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build, "llamacpp_patches", lambda: [])
    monkeypatch.setattr(build, "run", lambda command, cwd: commands.append(command))
    monkeypatch.setattr(build, "rocm_root_candidates", lambda: [rocm_path])
    monkeypatch.delenv("XLLAMACPP_BUILD_CUDA", raising=False)
    monkeypatch.delenv("CMAKE_HIP_COMPILER_ROCM_LIB", raising=False)
    monkeypatch.setenv("XLLAMACPP_BUILD_HIP", "1")
    monkeypatch.setenv("ROCM_PATH", str(rocm_path))
    monkeypatch.setenv("CMAKE_HIP_COMPILER", str(compiler))

    build.build_llamacpp()

    assert f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rocm_path}" in commands[0]
    assert f"-DCMAKE_HIP_COMPILER_ROCM_LIB={rocm_path / 'lib'}" in commands[0]


def make_rocm_root(root, lib_dir="lib"):
    """Create a minimal ROCm prefix shipping the HIP runtime CMake package."""
    config = Path(root) / lib_dir / "cmake" / "hip-lang" / "hip-lang-config.cmake"
    config.parent.mkdir(parents=True)
    config.touch()
    return Path(root)


def test_rocm_root_prefers_the_configured_prefix(tmp_path, monkeypatch):
    configured = make_rocm_root(tmp_path / "rocm-7.2.4")
    fallback = make_rocm_root(tmp_path / "rocm-6.4.1")
    monkeypatch.setattr(
        build, "rocm_root_candidates", lambda: [configured, fallback]
    )

    assert build.rocm_root() == configured


def test_rocm_root_skips_prefixes_without_the_hip_package(tmp_path, monkeypatch):
    # A prefix that only carries the ROCm runtime libraries (no hip-lang)
    # makes CMake abort with "does not contain the HIP runtime CMake package".
    runtime_only = tmp_path / "rocm-runtime-only"
    (runtime_only / "lib").mkdir(parents=True)
    usable = make_rocm_root(tmp_path / "rocm-6.4.1", lib_dir="lib64")
    monkeypatch.setattr(
        build, "rocm_root_candidates", lambda: [runtime_only, usable]
    )

    assert build.rocm_root() == usable


def test_rocm_root_reports_a_missing_hip_package(tmp_path, monkeypatch):
    empty = tmp_path / "rocm"
    empty.mkdir()
    monkeypatch.setattr(build, "rocm_root_candidates", lambda: [empty])

    with pytest.raises(SystemExit) as excinfo:
        build.rocm_root()

    message = str(excinfo.value)
    assert "hip-lang" in message
    assert "hip-dev" in message
    assert str(empty) in message


def test_rocm_root_candidates_follow_the_configured_compiler(tmp_path, monkeypatch):
    rocm_path = tmp_path / "rocm-7.2.4"
    compiler = rocm_path / "lib" / "llvm" / "bin" / "clang"
    monkeypatch.setenv("ROCM_PATH", str(rocm_path))
    monkeypatch.setenv("CMAKE_HIP_COMPILER", str(compiler))

    assert build.rocm_root_candidates()[0] == rocm_path


def test_all_llamacpp_patches_apply_cleanly():
    if not (build.PROJECT / ".git").exists():
        pytest.skip("llama.cpp submodule is not checked out")
    patches = build.llamacpp_patches()
    assert patches, "expected at least one llama.cpp patch"
    for patch in patches:
        result = subprocess.run(
            ["git", "apply", "--check", str(patch)],
            cwd=build.PROJECT,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"{patch.name} failed git apply --check:\n{result.stderr}"
        )


def find_cxx_compiler(tmp_path: Path):
    """Return a working C++17 compiler, preferring CXX / c++ / g++ over clang++."""
    # On Windows GitHub runners, LLVM's preinstalled clang++ can lag behind
    # the installed MSVC STL headers (failing with STL1000), while c++ / g++
    # uses MinGW's libstdc++ (matching test_server_startup.py).
    candidates = []
    if env_cxx := os.environ.get("CXX"):
        candidates.append(env_cxx)
    candidates.extend(("c++", "g++", "clang++"))

    probe_src = tmp_path / "probe.cpp"
    probe_src.write_text("#include <array>\nint main() { return 0; }\n")
    probe_exe = tmp_path / (
        "probe.exe" if build.platform.system() == "Windows" else "probe"
    )

    seen = set()
    for name in candidates:
        compiler = shutil.which(name)
        if not compiler:
            continue
        key = os.path.normcase(os.path.realpath(compiler))
        if key in seen:
            continue
        seen.add(key)
        res = subprocess.run(
            [compiler, "-std=c++17", str(probe_src), "-o", str(probe_exe)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return compiler
    return None


def test_find_cxx_compiler_skips_broken_candidate(tmp_path, monkeypatch):
    monkeypatch.delenv("CXX", raising=False)
    resolved = {
        "c++": None,
        "g++": str(tmp_path / "fake-g++"),
        "clang++": str(tmp_path / "fake-clang++"),
    }
    monkeypatch.setattr(shutil, "which", lambda name: resolved.get(name))

    tried = []

    def fake_run(cmd, **kwargs):
        tried.append(cmd[0])
        rc = 1 if cmd[0] == resolved["g++"] else 0
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert find_cxx_compiler(tmp_path) == resolved["clang++"]
    assert tried == [resolved["g++"], resolved["clang++"]]


def test_hip_host_bf16_cast_patch(tmp_path):
    """Verify 0004-hip-host-bf16-cast.patch bypasses HIP host bf16 intrinsics."""
    compiler = find_cxx_compiler(tmp_path)
    if not compiler:
        pytest.skip("requires a working C++17 compiler")
    src_convert = build.PROJECT / "ggml/src/ggml-cuda/convert.cuh"
    if not src_convert.is_file():
        pytest.skip("llama.cpp submodule is not checked out")

    # Apply the patch to an isolated copy of convert.cuh.
    repo = tmp_path / "llama"
    dst_convert = repo / "ggml/src/ggml-cuda/convert.cuh"
    dst_convert.parent.mkdir(parents=True)
    shutil.copy2(src_convert, dst_convert)
    run_git(repo, "init")
    run_git(
        repo,
        "apply",
        str(ROOT / "patches/llama.cpp/0004-hip-host-bf16-cast.patch"),
    )

    # Provide minimal CUDA/HIP stubs alongside the real ggml.h / ggml-impl.h.
    # Leave __float2bfloat16 / __bfloat162float undefined so linking fails if
    # the HIP host path ever invokes them (and thus risks emitting __truncsfbf2).
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    (stub_dir / "common-float.cuh").write_text(
        """
#pragma once
#include "ggml.h"
#include "ggml-impl.h"
#include <cstdint>
#include <cstring>
#include <type_traits>

#define __host__
#define __device__

struct half { uint16_t x; half() = default; half(float) : x(0) {} operator float() const { return 0.0f; } };
struct float2 { float x, y; };
struct half2 { half x, y; };
struct alignas(2) nv_bfloat16 { uint16_t x; nv_bfloat16() = default; };
struct nv_bfloat162 { nv_bfloat16 x, y; };
typedef void * cudaStream_t;

inline float2 make_float2(float x, float y) { return {x, y}; }
inline uint8_t ggml_cuda_fp32_to_f8_e4m3(float) { return 0; }
inline float ggml_cuda_f8_e4m3_to_fp32(uint8_t) { return 0.0f; }
inline half2 __float22half2_rn(float2) { return {}; }
inline nv_bfloat16 __low2bfloat16(nv_bfloat162 v) { return v.x; }
inline nv_bfloat16 __high2bfloat16(nv_bfloat162 v) { return v.y; }
inline nv_bfloat162 __float22bfloat162_rn(float2) { return {}; }

// Intentionally undefined: linking must succeed without referencing these.
nv_bfloat16 __float2bfloat16(float);
float __bfloat162float(nv_bfloat16);
"""
    )

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        """
#include "convert.cuh"
#include <cmath>
#include <cstdio>

static uint16_t to_bits(nv_bfloat16 v) {
    uint16_t b;
    memcpy(&b, &v, sizeof(b));
    return b;
}

int main() {
    auto check = [](float input, uint16_t expected_bits) {
        nv_bfloat16 bf = ggml_cuda_cast<nv_bfloat16>(input);
        uint16_t got = to_bits(bf);
        if (got != expected_bits) {
            std::fprintf(stderr, "f32->bf16(%g): got 0x%04x, expected 0x%04x\\n",
                         input, got, expected_bits);
            return false;
        }
        float back = ggml_cuda_cast<float>(bf);
        ggml_bf16_t ref{expected_bits};
        float expected_back = ggml_compute_bf16_to_fp32(ref);
        if (std::isnan(expected_back)) {
            if (!std::isnan(back)) return false;
        } else if (back != expected_back || std::signbit(back) != std::signbit(expected_back)) {
            std::fprintf(stderr, "bf16->f32(0x%04x): got %g, expected %g\\n",
                         expected_bits, back, expected_back);
            return false;
        }
        return true;
    };

    if (!check(0.0f, 0x0000)) return 1;
    if (!check(-0.0f, 0x8000)) return 2;
    if (!check(1.0f, 0x3f80)) return 3;
    if (!check(-1.5f, 0xbfc0)) return 4;
    if (!check(INFINITY, 0x7f80)) return 5;
    if (!check(-INFINITY, 0xff80)) return 6;
    nv_bfloat16 nan_bf = ggml_cuda_cast<nv_bfloat16>(NAN);
    if (!std::isnan(ggml_cuda_cast<float>(nan_bf))) return 7;
    return 0;
}
"""
    )

    exe = tmp_path / ("driver.exe" if build.platform.system() == "Windows" else "driver")
    compile_res = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-DGGML_USE_HIP",
            "-I",
            str(stub_dir),
            "-I",
            str(dst_convert.parent),
            "-I",
            str(build.PROJECT / "ggml/include"),
            "-I",
            str(build.PROJECT / "ggml/src"),
            str(driver),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert compile_res.returncode == 0, compile_res.stdout + compile_res.stderr

    run_res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run_res.returncode == 0, run_res.stdout + run_res.stderr


def test_copy_libs_stages_shaderc_combined_and_skips_intermediates(
    tmp_path, monkeypatch
):
    copy_spec = importlib.util.spec_from_file_location(
        "xllamacpp_scripts_copy_libs", ROOT / "scripts" / "copy_libs.py"
    )
    copy_libs = importlib.util.module_from_spec(copy_spec)
    copy_spec.loader.exec_module(copy_libs)

    build_dir = tmp_path / "thirdparty" / "llama.cpp" / "build"
    combined = build_dir / "vk-shaderc" / "lib" / "Release" / "shaderc_combined.lib"
    intermediate = build_dir / "vk-shaderc" / "sc" / "libshaderc" / "shaderc.lib"
    vk_lib = build_dir / "ggml" / "src" / "ggml-vulkan" / "Release" / "ggml-vulkan.lib"
    for path in (combined, intermediate, vk_lib):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")

    monkeypatch.setattr(copy_libs, "ROOT", str(tmp_path))
    copy_libs.copy_library_files()

    staged = tmp_path / "src" / "llama.cpp" / "lib"
    assert (staged / "ggml-vulkan.lib").exists()
    assert (staged / "shaderc_combined.lib").exists()
    assert not (staged / "shaderc.lib").exists()


@pytest.mark.parametrize("target_platform", ["Windows", "Linux", "Darwin"])
def test_setup_links_shaderc_combined_for_vulkan(monkeypatch, target_platform):
    import setuptools

    captured = {}

    def fake_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(setuptools, "setup", fake_setup)
    monkeypatch.setattr("platform.system", lambda: target_platform)
    monkeypatch.setattr("platform.processor", lambda: "x86_64")
    monkeypatch.setenv("XLLAMACPP_BUILD_VULKAN", "1")
    monkeypatch.delenv("XLLAMACPP_BUILD_CUDA", raising=False)
    monkeypatch.delenv("XLLAMACPP_BUILD_HIP", raising=False)
    monkeypatch.setenv("VULKAN_SDK", "C:\\VulkanSDK\\1.4.313.2")

    setup_spec = importlib.util.spec_from_file_location(
        "xllamacpp_setup_vulkan_test", ROOT / "setup.py"
    )
    setup_mod = importlib.util.module_from_spec(setup_spec)
    # Executing setup.py for Darwin mutates os.environ (LDFLAGS,
    # MACOSX_DEPLOYMENT_TARGET), which monkeypatch does not track unless
    # modified through it; snapshot and restore so later tests (e.g. CMake
    # builds on Linux) do not inherit macOS linker flags.
    env_before = os.environ.copy()
    try:
        setup_spec.loader.exec_module(setup_mod)
    finally:
        for key in list(os.environ):
            if key not in env_before:
                os.environ.pop(key, None)
        for key, value in env_before.items():
            if os.environ.get(key) != value:
                os.environ[key] = value

    ext = captured["ext_modules"][0]
    if target_platform == "Windows":
        assert "ggml-vulkan" in ext.libraries
        assert "shaderc_combined" in ext.libraries
        assert ext.libraries.index("ggml-vulkan") < ext.libraries.index(
            "shaderc_combined"
        )
        assert ext.library_dirs[0] == setup_mod.LLAMACPP_LIBS_DIR
    else:
        names = [Path(obj).name for obj in ext.extra_objects]
        assert "libggml-vulkan.a" in names
        assert "libshaderc_combined.a" in names
        assert names.index("libggml-vulkan.a") < names.index("libshaderc_combined.a")
