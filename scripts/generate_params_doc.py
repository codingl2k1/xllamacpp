#!/usr/bin/env python3
"""
Generate parameter documentation for CommonParams and its sub-classes.

Extracts Python-exposed properties (name, type, docstring) from the Cython
.pyx wrapper, cross-references them with default values and comments from the
C++ common.h header, applies literal Python constructor defaults, and produces
a Markdown reference document.

Usage:
    python scripts/generate_params_doc.py                    # write to params_reference.md
    python scripts/generate_params_doc.py -o docs/ref.md     # write to a specific file
    python scripts/generate_params_doc.py -o -               # write to stdout
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYX_FILE = PROJECT_ROOT / "src" / "xllamacpp" / "xllamacpp.pyx"
COMMON_H = PROJECT_ROOT / "thirdparty" / "llama.cpp" / "common" / "common.h"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class PropertyInfo:
    name: str
    python_type: str = ""
    docstring: str = ""
    has_setter: bool = False
    python_default: str | None = None


@dataclass
class ClassInfo:
    name: str
    properties: list[PropertyInfo] = field(default_factory=list)
    description: str = ""


@dataclass
class CppFieldInfo:
    """Field information extracted from common.h."""
    name: str
    cpp_type: str = ""
    default: str = ""
    comment: str = ""


# ---------------------------------------------------------------------------
# Parse .pyx file
# ---------------------------------------------------------------------------

# Classes we care about
TARGET_CLASSES = [
    "CommonParams",
    "CommonParamsMoeCacheFitKeep",
    "CommonParamsSampling",
    "CommonParamsModel",
    "CommonParamsSpeculative",
    "CommonParamsSpeculativeDraft",
    "CommonParamsSpeculativeNgramMod",
    "CommonParamsSpeculativeNgramMap",
    "CommonParamsSpeculativeNgramCache",
    "CommonParamsDiffusion",
    "CpuParams",
    "CommonAdapterLoraInfo",
]

# Class descriptions (English)
CLASS_DESCRIPTIONS = {
    "CommonParams": "The central configuration object. Controls model loading, inference, sampling, server behavior, and more. Create via `xlc.CommonParams()`.",
    "CommonParamsSampling": "Sampling parameters that control token generation strategy. Access via `params.sampling`.",
    "CommonParamsMoeCacheFitKeep": "Flags controlling which explicitly configured parameters MoE cache fitting preserves. Access via `params.moe_cache_fit_keep`.",
    "CommonParamsModel": "Model path and source parameters. Access via `params.model`.",
    "CommonParamsSpeculative": "Speculative decoding parameters. Access via `params.speculative`.",
    "CommonParamsSpeculativeDraft": "Draft-model speculative decoding parameters. Access via `params.speculative.draft`.",
    "CommonParamsSpeculativeNgramMod": "Parameters for the `COMMON_SPECULATIVE_TYPE_NGRAM_MOD` speculative method. Access via `params.speculative.ngram_mod`.",
    "CommonParamsSpeculativeNgramMap": "N-gram lookup parameters shared by the `NGRAM_SIMPLE`, `NGRAM_MAP_K`, and `NGRAM_MAP_K4V` speculative methods. Access via `params.speculative.ngram_simple`, `params.speculative.ngram_map_k`, or `params.speculative.ngram_map_k4v`.",
    "CommonParamsSpeculativeNgramCache": "N-gram cache file parameters for lookup decoding. Access via `params.speculative.ngram_cache`.",
    "CommonParamsDiffusion": "Diffusion model parameters. Access via `params.diffusion`.",
    "CpuParams": "CPU threading and scheduling parameters. Access via `params.cpuparams` or `params.cpuparams_batch`.",
    "CommonAdapterLoraInfo": "LoRA adapter info. Create via `xlc.CommonAdapterLoraInfo(path, scale)`.",
}

# Detailed per-field descriptions, keyed by ``(class_name, property_name)``.
# These take precedence over both the .pyx docstring and the common.h comment,
# and are used where the sources are missing or too terse to explain behavior
# (see https://github.com/xorbitsai/xllamacpp/issues/177).
FIELD_DESCRIPTIONS: dict[tuple[str, str], str] = {
    ("CommonParams", "port"):
        "Server listening port; 0 selects an available port automatically.",
    ("CommonParamsModel", "shards"):
        "Additional local shard paths for a split GGUF model; the primary path is included automatically.",
    ("CommonParams", "models_memory_margin"):
        "MiB of device memory to keep free when loading router models (0 disables accounting). "
        "Router mode is disabled in the Python Server API.",
    ("CommonParams", "moe_cache_fit_keep"):
        "Parameters preserved during MoE cache fitting. Assigning the corresponding Python settings sets these flags automatically. "
        "Clear a flag to allow automatic fitting where applicable. See CommonParamsMoeCacheFitKeep.",
    ("CommonParams", "cache_ram_explicit"):
        "Whether the RAM prompt cache size was explicitly configured. Setting cache_ram_mib enables this flag, "
        "including for decision models that disable the RAM cache by default.",
    ("CommonParams", "cache_disk_path"):
        "Existing directory for the experimental disk prompt cache (empty disables it). Requires the RAM prompt cache.",
    ("CommonParams", "service_sock"):
        "UNIX socket of the router service API (empty disables it). The Python Server API requires a single model and rejects a service socket.",
    ("CommonParams", "chat_input_special"):
        "Recognize special token strings in user input. Disabling this requires Jinja and is experimental.",
    ("CommonParamsSampling", "user_sampling_config"):
        "Unsigned 64-bit mask of explicitly configured sampling settings. Assigning a setting with a corresponding "
        "common_params_sampling_config flag sets that bit to preserve the value when the model supplies sampling defaults. "
        "Clear a bit to allow the model default for that setting.",
    ("CommonParamsSampling", "logit_bias"):
        "Logit biases to apply. Construct entries with `xlc.LlamaLogitBias(token, bias)`. "
        "Assign the returned list after editing its entries to apply the changes.",
    ("CommonParamsSampling", "logit_bias_eog"):
        "Pre-calculated logit biases for EOG tokens. Construct entries with `xlc.LlamaLogitBias(token, bias)`. "
        "Assign the returned list after editing its entries to apply the changes.",
    # -- CommonParamsSpeculative ------------------------------------------------
    ("CommonParamsSpeculative", "types"):
        "List of speculative decoding methods to enable. Draft-model-free methods: "
        "`COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE`, `NGRAM_MAP_K`, `NGRAM_MAP_K4V`, `NGRAM_MOD`, `NGRAM_CACHE`. "
        "Draft-model methods: `COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE`, `DRAFT_MTP`, `DRAFT_EAGLE3`, `DRAFT_DFLASH`, `DRAFT_DSPARK`, `DRAFT_DFLASH2`, `DRAFT_LILICORR`. "
        "Setting a draft model path also enables draft decoding automatically.",
    ("CommonParamsSpeculative", "draft"):
        "Draft-model speculative decoding configuration (draft model path, draft window, acceptance thresholds). "
        "See CommonParamsSpeculativeDraft.",
    ("CommonParamsSpeculative", "ngram_mod"):
        "Parameters for the `COMMON_SPECULATIVE_TYPE_NGRAM_MOD` method. See CommonParamsSpeculativeNgramMod.",
    ("CommonParamsSpeculative", "ngram_simple"):
        "Parameters for the `COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE` method. See CommonParamsSpeculativeNgramMap.",
    ("CommonParamsSpeculative", "ngram_map_k"):
        "Parameters for the `COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K` method (n-gram keys only). See CommonParamsSpeculativeNgramMap.",
    ("CommonParamsSpeculative", "ngram_map_k4v"):
        "Parameters for the `COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V` method (n-gram keys with up to 4 m-gram values). "
        "See CommonParamsSpeculativeNgramMap.",
    ("CommonParamsSpeculative", "ngram_cache"):
        "Static/dynamic n-gram cache file paths for lookup decoding. See CommonParamsSpeculativeNgramCache.",
    # -- CommonParamsSpeculativeDraft -------------------------------------------
    ("CommonParamsSpeculativeDraft", "n_max"):
        "Maximum number of tokens the draft model proposes per step. Larger windows accept more tokens per "
        "target-model pass but waste compute when drafts are rejected.",
    ("CommonParamsSpeculativeDraft", "n_min"):
        "Minimum number of draft tokens to propose before verification; adaptive drafting does not stop below this count.",
    ("CommonParamsSpeculativeDraft", "p_split"):
        "Probability threshold used to split the draft sequence during adaptive drafting.",
    ("CommonParamsSpeculativeDraft", "p_min"):
        "Minimum probability for a drafted token to be accepted (greedy verification); tokens below it are rejected.",
    ("CommonParamsSpeculativeDraft", "backend_sampling"):
        "Offload draft-model sampling to the backend (default: on).",
    ("CommonParamsSpeculativeDraft", "mparams"):
        "Draft model location. Set `mparams.path` to a smaller, same-family GGUF — draft and target models must share "
        "the same tokenizer/vocabulary. Setting a path automatically enables draft-model speculative decoding. "
        "See CommonParamsModel.",
    ("CommonParamsSpeculativeDraft", "ctx_paired"):
        "Whether the draft context can share compute buffers with the target context during memory fitting. "
        "Server sets this flag when loading a model.",
    ("CommonParamsSpeculativeDraft", "n_gpu_layers"):
        "Number of draft-model layers to store in VRAM (-1 = use default).",
    ("CommonParamsSpeculativeDraft", "cache_type_k"):
        "KV cache data type for K in the draft model.",
    ("CommonParamsSpeculativeDraft", "cache_type_v"):
        "KV cache data type for V in the draft model.",
    ("CommonParamsSpeculativeDraft", "cpuparams"):
        "CPU threading/scheduling parameters for the draft model's non-batch path. See CpuParams.",
    ("CommonParamsSpeculativeDraft", "cpuparams_batch"):
        "CPU threading/scheduling parameters for the draft model's batch path. See CpuParams.",
    ("CommonParamsSpeculativeDraft", "devices"):
        "Comma-separated device names for draft-model offloading. Empty selects automatically, 'none' disables offloading.",
    ("CommonParamsSpeculativeDraft", "tensor_buft_overrides"):
        "Tensor buffer-type overrides for the draft model.",
    # -- CommonParamsSpeculativeNgramMod ----------------------------------------
    ("CommonParamsSpeculativeNgramMod", "n_match"):
        "Number of tokens that must match in the n-gram lookup for the mod method to propose a continuation.",
    ("CommonParamsSpeculativeNgramMod", "n_max"):
        "Maximum number of tokens to draft per step for the mod method.",
    ("CommonParamsSpeculativeNgramMod", "n_min"):
        "Minimum number of tokens to draft per step for the mod method.",
    # -- CommonParamsSpeculativeNgramMap ----------------------------------------
    ("CommonParamsSpeculativeNgramMap", "size_n"):
        "N-gram size used when looking up candidate continuations in the prompt/generation history.",
    ("CommonParamsSpeculativeNgramMap", "size_m"):
        "M-gram size of the speculative token sequence proposed on a successful lookup.",
    ("CommonParamsSpeculativeNgramMap", "min_hits"):
        "Minimum number of n-gram/m-gram lookup hits required for an m-gram to be proposed.",
    # -- CommonParamsSpeculativeNgramCache --------------------------------------
    ("CommonParamsSpeculativeNgramCache", "lookup_cache_static"):
        "Path to a static (pre-built, read-only) n-gram cache file for lookup decoding.",
    ("CommonParamsSpeculativeNgramCache", "lookup_cache_dynamic"):
        "Path to a dynamic n-gram cache file that is updated during generation for lookup decoding.",
}


def _extract_first_docstring_line(raw: str) -> str:
    """Return only the first meaningful sentence of a multi-line docstring.

    Multi-line docstrings in the .pyx file often contain internal C++ type
    notes on subsequent lines (e.g. ``std_vector[llama_logit_bias] logit_bias``).
    We keep only the first non-empty line as the user-facing description.
    """
    for line in raw.split("\n"):
        line = line.strip()
        if line:
            return line
    return raw.strip()


def _constructor_arguments(signature: str) -> dict[str, str]:
    """Read literal defaults from a simple Python or Cython constructor signature."""
    # Convert Cython's `float scale=1.0` argument syntax to Python syntax.
    signature = re.sub(r"([,(])\s*\w+\s+(\w+)(?=\s*[=,)])", r"\1 \2", signature)
    try:
        arguments = ast.parse(signature.strip() + "\n    pass").body[0].args
    except SyntaxError:
        return {}
    defaults = {}
    for arg, default in zip(arguments.args[-len(arguments.defaults):], arguments.defaults):
        try:
            defaults[arg.arg] = repr(ast.literal_eval(default))
        except (ValueError, SyntaxError):
            continue
    return defaults


def parse_pyx(pyx_path: Path) -> dict[str, ClassInfo]:
    """Parse a .pyx file and extract class / property information."""
    text = pyx_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    classes: dict[str, ClassInfo] = {}
    current_class: ClassInfo | None = None
    current_prop: PropertyInfo | None = None
    in_property = False
    in_setter = False
    in_docstring = False
    docstring_lines: list[str] = []
    in_constructor = False
    argument_defaults: dict[str, str] = {}
    constructor_defaults: dict[str, str] = {}

    for line in lines:
        stripped = line.strip()

        # Detect class definition
        class_match = re.match(r"^cdef class (\w+)", stripped)
        if class_match:
            cls_name = class_match.group(1)
            in_constructor = False
            argument_defaults = {}
            constructor_defaults = {}
            if cls_name in TARGET_CLASSES:
                current_class = ClassInfo(name=cls_name)
                classes[cls_name] = current_class
                current_prop = None
                in_property = False
                in_setter = False
            else:
                current_class = None
            continue

        if current_class is None:
            continue

        # Literal assignments and constructor arguments override upstream defaults.
        if re.match(r"^    def __(?:cinit|init)__\(", line):
            in_constructor = True
            argument_defaults = _constructor_arguments(line)
        elif re.match(r"^    (?:def |cdef |@)", line):
            in_constructor = False
        if in_constructor:
            assignment = re.match(r"^        self\.(?:p|_owned_data)\.(\w+)\s*=\s*(.+)$", line)
            if assignment:
                member, expression = assignment.groups()
                if expression in argument_defaults:
                    constructor_defaults[member] = argument_defaults[expression]
                    continue
                try:
                    value = ast.literal_eval(expression)
                except (ValueError, SyntaxError):
                    pass
                else:
                    constructor_defaults[member] = repr(value)

        # Detect @property decorator
        if stripped == "@property":
            in_property = True
            in_setter = False
            continue

        # Detect setter decorator
        setter_match = re.match(r"^@(\w+)\.setter", stripped)
        if setter_match:
            in_setter = True
            in_property = False
            # Mark the corresponding property as having a setter
            prop_name = setter_match.group(1)
            for p in current_class.properties:
                if p.name == prop_name:
                    p.has_setter = True
                    break
            continue

        # After @property, parse the def line
        if in_property:
            def_match = re.match(r"^\s*def\s+(\w+)\s*\(self\)\s*(?:->\s*(.+?))?\s*:", stripped)
            if def_match:
                prop_name = def_match.group(1)
                prop_type = (def_match.group(2) or "").strip()
                current_prop = PropertyInfo(
                    name=prop_name,
                    python_type=prop_type,
                    python_default=constructor_defaults.get(prop_name),
                )
                current_class.properties.append(current_prop)
                in_property = False
                in_docstring = False
                docstring_lines = []
                continue

        # Parse docstring (immediately after the property def)
        if current_prop and not in_setter:
            if stripped.startswith('"""') and not in_docstring:
                # Might be a single-line docstring: """some text"""
                if stripped.endswith('"""') and len(stripped) > 3:
                    doc = stripped[3:-3].strip()
                    current_prop.docstring = doc
                    current_prop = None
                else:
                    in_docstring = True
                    doc_start = stripped[3:]  # remove leading """
                    if doc_start.strip():
                        docstring_lines.append(doc_start.strip())
                continue
            elif in_docstring:
                if '"""' in stripped:
                    doc_end = stripped.replace('"""', "").strip()
                    if doc_end:
                        docstring_lines.append(doc_end)
                    # Use only the first meaningful line to avoid leaking
                    # internal C++ type notes into the description.
                    full = "\n".join(docstring_lines)
                    current_prop.docstring = _extract_first_docstring_line(full)
                    in_docstring = False
                    current_prop = None
                else:
                    docstring_lines.append(stripped)
                continue

            # If we hit a return or cdef statement, stop tracking this property
            if stripped.startswith("return ") or stripped.startswith("cdef "):
                current_prop = None

    return classes


# ---------------------------------------------------------------------------
# Parse common.h
# ---------------------------------------------------------------------------

# Pre-compiled pattern for stripping C++ string and character literals
_RE_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def parse_common_h(h_path: Path) -> dict[str, dict[str, CppFieldInfo]]:
    """Parse common.h and extract struct field information.

    Returns ``{python_class_name: {field_name: CppFieldInfo}}``.
    """
    text = h_path.read_text(encoding="utf-8")
    # Give the anonymous MoE fitting flags a name for the struct field parser.
    keep = re.search(r"\bstruct\s*\{(?P<body>[^{}]*)\}\s*moe_cache_fit_keep\s*;", text)
    if keep:
        text = (
            text[:keep.start()]
            + "common_params_moe_cache_fit_keep moe_cache_fit_keep;"
            + text[keep.end():]
            + "\nstruct common_params_moe_cache_fit_keep {"
            + keep.group("body")
            + "};\n"
        )
    lines = text.splitlines()

    structs: dict[str, dict[str, CppFieldInfo]] = {}

    # Map C++ struct names to Python class names
    struct_to_class = {
        "common_params": "CommonParams",
        "common_params_moe_cache_fit_keep": "CommonParamsMoeCacheFitKeep",
        "common_params_sampling": "CommonParamsSampling",
        "common_params_model": "CommonParamsModel",
        "common_params_speculative": "CommonParamsSpeculative",
        "common_params_speculative_draft": "CommonParamsSpeculativeDraft",
        "common_params_speculative_ngram_mod": "CommonParamsSpeculativeNgramMod",
        "common_params_speculative_ngram_map": "CommonParamsSpeculativeNgramMap",
        "common_params_speculative_ngram_cache": "CommonParamsSpeculativeNgramCache",
        "common_params_diffusion": "CommonParamsDiffusion",
        "common_cpu_params": "CpuParams",
        "common_adapter_lora_info": "CommonAdapterLoraInfo",
    }

    current_struct: str | None = None
    current_fields: dict[str, CppFieldInfo] = {}
    brace_depth = 0
    pending_declaration = ""

    def _structural_brace_delta(s: str) -> int:
        """Count braces, including multiline initializers but not literals or comments."""
        s = _RE_STRING_LITERAL.sub("", s)
        s = s.split("//", 1)[0]
        return s.count("{") - s.count("}")

    for line in lines:
        stripped = line.strip()

        # Detect struct definition (must contain '{' to be a definition)
        struct_match = re.match(r"^struct\s+(\w+)\s*\{", stripped)
        if struct_match:
            name = struct_match.group(1)
            if name in struct_to_class:
                current_struct = struct_to_class[name]
                current_fields = {}
                structs[current_struct] = current_fields
                brace_depth = _structural_brace_delta(stripped)
                pending_declaration = ""
                continue

        if current_struct is None:
            continue

        previous_depth = brace_depth
        brace_depth += _structural_brace_delta(stripped)
        if brace_depth <= 0:
            current_struct = None
            continue

        # Skip blank lines, pure comment lines, and using declarations
        if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
            continue
        if stripped.startswith("using "):
            continue

        # Join multiline field initializers, and ignore method bodies.
        if pending_declaration:
            stripped = pending_declaration + " " + stripped
            pending_declaration = ""
        elif previous_depth != 1:
            continue
        if ";" not in stripped:
            if "=" in stripped:
                pending_declaration = stripped
            continue

        # Skip method declarations
        if re.match(r"^(bool|void|std::string|int|float|size_t|auto)\s+\w+\s*\(", stripped):
            continue
        if stripped.startswith("~"):
            continue

        # Extract trailing comment (after the semicolon)
        comment = ""
        semi_pos = stripped.find(";")
        if semi_pos < 0:
            continue
        after_semi = stripped[semi_pos + 1:].strip()
        if after_semi.startswith("//"):
            comment = after_semi[2:].strip()
            comment = re.sub(r"\s*//\s*NOLINT\s*$", "", comment)

        before_semi = stripped[:semi_pos]

        # Try to parse: [qualifiers] type name [= default];
        field_match = re.match(
            r"""
            ^
            (?:(?:enum|struct)\s+)?                  # optional enum/struct keyword
            (                                        # type group
                (?:const\s+)?                        # optional const
                [\w:]+                               # base type (e.g. int32_t, std::string, bool)
                (?:\s*<[^>]*(?:<[^>]*>[^>]*)?>)?     # optional template params (nested)
                (?:\s*\*)?                            # optional pointer
            )
            \s+
            (\w+)                                    # field name
            (?:\[\w*\])?                             # optional array brackets
            (?:\s*=\s*(.+?))?                        # optional default value (lazy)
            \s*$                                     # end
            """,
            before_semi.strip(),
            re.VERBOSE,
        )
        if field_match:
            cpp_type = field_match.group(1).strip()
            fname = field_match.group(2).strip()
            default = (field_match.group(3) or "").strip()

            # Clean up the default value
            default = default.rstrip(",").strip()
            default = re.sub(r"\s*//\s*NOLINT.*$", "", default).strip()
            default = re.sub(r"^NOLINT.*$", "", default).strip()
            # Remove C++ float suffix (e.g. 0.5f -> 0.5)
            default = re.sub(r"(\d+\.\d+)f\b", r"\1", default)
            # Clean up comment
            comment = re.sub(r"\s*//\s*NOLINT.*$", "", comment).strip()
            comment = re.sub(r"^NOLINT.*$", "", comment).strip()

            current_fields[fname] = CppFieldInfo(
                name=fname,
                cpp_type=cpp_type,
                default=default,
                comment=comment,
            )

    return structs


# ---------------------------------------------------------------------------
# Markdown generation
# ---------------------------------------------------------------------------

# Output order (alphabetical)
CLASS_ORDER = [
    "CommonAdapterLoraInfo",
    "CommonParams",
    "CommonParamsDiffusion",
    "CommonParamsModel",
    "CommonParamsMoeCacheFitKeep",
    "CommonParamsSampling",
    "CommonParamsSpeculative",
    "CommonParamsSpeculativeDraft",
    "CommonParamsSpeculativeNgramCache",
    "CommonParamsSpeculativeNgramMap",
    "CommonParamsSpeculativeNgramMod",
    "CpuParams",
]

# Property groups (CommonParams only, alphabetical within each group)
COMMON_PARAMS_GROUPS = [
    ("Attention / KV Cache", [
        "pooling_type", "attention_type", "flash_attn_type",
        "cache_type_k", "cache_type_v",
        "ctx_shift", "swa_full", "kv_unified",
    ]),
    ("Batched Bench", [
        "is_pp_shared", "is_tg_separate", "n_pp", "n_tg", "n_pl",
    ]),
    ("Behavior Flags", [
        "usage", "use_color", "special", "interactive", "single_turn",
        "prompt_cache_all", "prompt_cache_ro",
        "escape", "multiline_input", "simple_io",
        "cont_batching", "no_perf", "show_timings",
        "load_mode", "lazy_mode", "no_alloc",
        "verbose_prompt", "display_prompt", "warmup", "check_tensors",
        "offline", "load_mtp",
    ]),
    ("CPU", [
        "cpuparams", "cpuparams_batch", "numa",
    ]),
    ("CVector Generator", [
        "n_pca_batch", "n_pca_iterations",
    ]),
    ("Control Vector", [
        "control_vector_layer_start", "control_vector_layer_end",
    ]),
    ("Embedding", [
        "embedding", "embd_normalize", "embd_out", "embd_sep", "cls_sep",
    ]),
    ("GPU / Offloading", [
        "n_gpu_layers", "main_gpu", "devices", "tensor_split", "split_mode",
        "fit_params", "fit_params_print", "fit_params_min_ctx", "fit_params_target",
        "no_kv_offload", "no_op_offload", "no_extra_bufts", "no_host",
        "moe_cache_size", "moe_cache_cpu_share", "moe_cache_fit", "moe_cache_fit_keep",
    ]),
    ("IMatrix", [
        "n_out_freq", "n_save_freq", "i_chunk", "imat_dat", "n_probe_chunks",
        "process_output", "compute_ppl", "show_statistics", "activation_statistics", "parse_special", "dkl_probe",
    ]),
    ("Inference", [
        "n_predict", "n_ctx", "n_batch", "n_ubatch", "n_keep", "n_chunks",
        "n_parallel", "n_sequences", "n_outputs_max", "n_outputs_max_per_seq",
        "grp_attn_n", "grp_attn_w", "n_print",
    ]),
    ("LoRA", [
        "lora_init_without_apply", "lora_adapters",
    ]),
    ("Model", [
        "model", "model_alias", "model_tags", "hf_token",
    ]),
    ("Multimodal", [
        "mmproj", "mmproj_use_gpu", "mmproj_device", "no_mmproj", "image",
        "image_min_tokens", "image_max_tokens", "mtmd_batch_max_tokens",
        "video_fps", "video_timestamp_interval_ms", "video_ffmpeg_bin_dir",
    ]),
    ("Output / Logging", [
        "logits_file", "logits_output_dir", "save_logits", "tensor_filter",
        "verbosity", "out_file", "path_prompts_log_dir", "is_gen_docs",
    ]),
    ("Perplexity / Benchmarks", [
        "ppl_stride", "ppl_output_type",
        "hellaswag", "hellaswag_tasks",
        "winogrande", "winogrande_tasks",
        "multiple_choice", "multiple_choice_tasks",
        "kl_divergence", "check",
    ]),
    ("Prompt / Input", [
        "prompt", "prompt_file", "system_prompt", "path_prompt_cache", "input_prefix", "input_suffix",
        "input_prefix_bos", "antiprompt", "in_files",
    ]),
    ("Retrieval / Passkey", [
        "context_files", "chunk_size", "chunk_separator",
        "n_junk", "i_pos",
    ]),
    ("RoPE / YaRN", [
        "rope_freq_base", "rope_freq_scale", "rope_scaling_type",
        "yarn_ext_factor", "yarn_attn_factor", "yarn_beta_fast", "yarn_beta_slow", "yarn_orig_ctx",
    ]),
    ("Server", [
        "port", "hostnames", "reuse_port", "public_path", "api_prefix", "server_base",
        "server_connect", "server_connect_code",
        "timeout_read", "timeout_write", "n_threads_http",
        "n_cache_reuse", "cache_prompt", "cache_idle_slots", "kv_unified_preempt", "n_ctx_checkpoints",
        "checkpoint_min_step", "kv_unified_per_slot", "cache_ram_mib", "cache_ram_explicit",
        "cache_disk_path", "cache_disk_max_size_mib", "cache_disk_min_tokens",
        "chat_template", "use_jinja", "enable_chat_template", "force_pure_content_parser",
        "reasoning_format", "enable_reasoning",
        "prefill_assistant", "chat_input_special", "sleep_idle_seconds",
        "api_keys", "ssl_file_key", "ssl_file_cert",
        "default_template_kwargs", "preserve_reasoning_specified",
        "cors_origins", "cors_origins_explicit", "cors_methods", "cors_headers", "cors_credentials",
        "ui", "ui_mcp_proxy", "ui_mcp_proxy_allow_private_urls", "ui_config_json",
        "server_tools", "server_tools_runtime", "server_tools_allow_unauth", "mcp_servers_config", "mcp_servers_json",
        "endpoint_slots", "endpoint_props", "endpoint_metrics",
        "models_dir", "models_preset", "models_preset_hf", "models_max", "models_memory_margin", "models_autoload", "service_sock",
        "log_json", "slot_save_path", "media_path", "media_allow_private_urls", "slot_prompt_similarity", "sse_ping_interval",
    ]),
    ("Sub-params", [
        "sampling", "speculative", "diffusion",
    ]),
    ("Tensor Buffer Overrides", [
        "tensor_buft_overrides",
    ]),
    ("Text-to-Speech", [
        "tts_lang", "tts_voice", "tts_speaker_file", "tts_speaker_text",
    ]),
    ("Tokenization", [
        "tokenize_ids", "tokenize_stdin", "tokenize_no_bos", "tokenize_show_count",
    ]),
]


def _clean_default(raw: str) -> str:
    """Clean a C++ default value into a more readable form."""
    if not raw:
        return ""
    raw = raw.strip()
    # Remove C++ float suffix (e.g. 0.5f -> 0.5)
    raw = re.sub(r"(\d+\.\d+)f\b", r"\1", raw)
    # Keep well-known constants as-is
    if raw == "LLAMA_DEFAULT_SEED":
        return "LLAMA_DEFAULT_SEED"
    # Empty brace initializer -> []
    if raw in ("{}", "{ }"):
        return "[]"
    # Empty string literal
    if raw == '""':
        return '""'
    return raw


def _format_type(python_type: str) -> str:
    """Format a Python type annotation for display."""
    if not python_type:
        return ""
    # Strip the module prefix
    python_type = python_type.replace("xllamacpp.", "")
    return python_type


def _build_linkify_pattern(linkable_classes: set[str]) -> re.Pattern | None:
    """Build a compiled regex that matches any linkable class name.

    Returns *None* when there are no linkable classes.
    """
    if not linkable_classes:
        return None
    # Sort by length descending so longer names match first
    sorted_names = sorted(linkable_classes, key=len, reverse=True)
    # Word boundaries prevent matching a class name as a substring of a longer
    # identifier (e.g. "CommonParamsSpeculative" inside "CommonParamsSpeculativeDraft"),
    # which previously produced broken links like "[CommonParamsSpeculative](#...)Draft".
    return re.compile(r"\b(?:" + "|".join(re.escape(n) for n in sorted_names) + r")\b")


def _linkify_type(text: str, pattern: re.Pattern | None) -> str:
    """Replace class names in *text* with Markdown anchor links.

    Example::

        'CommonParamsSampling' -> '[CommonParamsSampling](#commonparamssampling)'
        'list[CommonAdapterLoraInfo]' -> 'list[[CommonAdapterLoraInfo](#commonadapterlorainfo)]'
    """
    if not text or pattern is None:
        return text

    def _replace(m: re.Match) -> str:
        cls_name = m.group(0)
        return f"[{cls_name}](#{cls_name.lower()})"

    return pattern.sub(_replace, text)


def generate_markdown(
    pyx_classes: dict[str, ClassInfo],
    cpp_structs: dict[str, dict[str, CppFieldInfo]],
    sort_fields: bool = True,
) -> str:
    """Generate the full Markdown document."""
    out: list[str] = []

    out.append("# xllamacpp Parameters Reference\n")
    out.append(
        "This document is auto-generated from the Cython wrapper (`.pyx`) and the C++ `common.h` header.\n"
        "It lists **all Python-accessible properties** of each configuration class, "
        "along with their types, default values, and descriptions.\n"
    )
    out.append("> **Regenerate**: `python scripts/generate_params_doc.py`\n")

    # Table of contents
    out.append("## Table of Contents\n")
    for cls_name in CLASS_ORDER:
        if cls_name in pyx_classes:
            anchor = cls_name.lower()
            out.append(f"- [{cls_name}](#{anchor})")
    out.append("")

    # Collect all documented class names for cross-reference links
    linkable_classes = {name for name in CLASS_ORDER if name in pyx_classes}
    linkify_pattern = _build_linkify_pattern(linkable_classes)

    for cls_name in CLASS_ORDER:
        cls = pyx_classes.get(cls_name)
        if cls is None:
            continue

        cpp_fields = cpp_structs.get(cls_name, {})
        desc = CLASS_DESCRIPTIONS.get(cls_name, "")

        out.append(f"---\n")
        out.append(f"## {cls_name}\n")
        if desc:
            out.append(f"{desc}\n")

        # Collect all property names for this class
        all_prop_names = {p.name for p in cls.properties}

        # CommonParams uses grouped output
        if cls_name == "CommonParams":
            grouped_names: set[str] = set()
            for group_name, group_fields in COMMON_PARAMS_GROUPS:
                # Filter to properties that actually exist
                existing = [f for f in group_fields if f in all_prop_names]
                if not existing:
                    continue
                grouped_names.update(existing)

                out.append(f"### {group_name}\n")
                out.append("| Property | Type | Default | R/W | Description |")
                out.append("|:---------|:-----|:--------|:---:|:------------|")

                if sort_fields:
                    existing = sorted(existing)

                for prop_name in existing:
                    prop = next(p for p in cls.properties if p.name == prop_name)
                    cpp = cpp_fields.get(prop_name)
                    _write_prop_row(out, prop, cpp, linkify_pattern, cls_name)

                out.append("")

            # Ungrouped properties
            ungrouped = [p for p in cls.properties if p.name not in grouped_names]
            if ungrouped:
                if sort_fields:
                    ungrouped = sorted(ungrouped, key=lambda p: p.name)
                out.append("### Other\n")
                out.append("| Property | Type | Default | R/W | Description |")
                out.append("|:---------|:-----|:--------|:---:|:------------|")
                for prop in ungrouped:
                    cpp = cpp_fields.get(prop.name)
                    _write_prop_row(out, prop, cpp, linkify_pattern, cls_name)
                out.append("")
        else:
            # Non-CommonParams classes: flat table
            props = cls.properties
            if sort_fields:
                props = sorted(props, key=lambda p: p.name)
            out.append("| Property | Type | Default | R/W | Description |")
            out.append("|:---------|:-----|:--------|:---:|:------------|")
            for prop in props:
                cpp = cpp_fields.get(prop.name)
                _write_prop_row(out, prop, cpp, linkify_pattern, cls_name)
            out.append("")

    return "\n".join(out)


def _write_prop_row(
    out: list[str],
    prop: PropertyInfo,
    cpp: CppFieldInfo | None,
    linkify_pattern: re.Pattern | None = None,
    cls_name: str = "",
):
    """Append a single property row to the Markdown table."""
    ptype = _format_type(prop.python_type)
    default = ""
    desc = prop.docstring

    if cpp:
        default = _clean_default(cpp.default)
        if not default:
            if ptype == "str" and (
                cpp.cpp_type == "std::string" or cpp.cpp_type.startswith("std::vector<")
            ):
                default = '\"\"'
            elif ptype.startswith("list") and cpp.cpp_type.startswith("std::vector<"):
                default = "[]"
        # If the .pyx docstring is empty or shorter, prefer the C++ comment
        if cpp.comment and (not desc or len(desc) < len(cpp.comment)):
            desc = cpp.comment

    if prop.python_default is not None:
        default = prop.python_default

    # Manually curated descriptions take precedence over both sources
    override = FIELD_DESCRIPTIONS.get((cls_name, prop.name))
    if override:
        desc = override

    rw = "R/W" if prop.has_setter else "R"
    # Escape pipe characters for Markdown tables
    desc = desc.replace("|", "\\|")
    default = default.replace("|", "\\|")

    # Add cross-reference links for documented class names
    ptype = _linkify_type(ptype, linkify_pattern)
    desc = _linkify_type(desc, linkify_pattern)

    out.append(f"| `{prop.name}` | {ptype} | `{default}` | {rw} | {desc} |")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate Markdown documentation for CommonParams and related classes."
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="params_reference.md",
        help="Output file path (default: params_reference.md in cwd). Use '-' for stdout.",
    )
    parser.add_argument(
        "--pyx",
        type=str,
        default=str(PYX_FILE),
        help=f"Path to the .pyx file (default: {PYX_FILE})",
    )
    parser.add_argument(
        "--header",
        type=str,
        default=str(COMMON_H),
        help=f"Path to common.h (default: {COMMON_H})",
    )
    parser.add_argument(
        "--no-sort",
        action="store_true",
        default=False,
        help="Disable alphabetical sorting of fields within each section.",
    )
    args = parser.parse_args()

    pyx_path = Path(args.pyx)
    h_path = Path(args.header)

    if not pyx_path.exists():
        print(f"Error: .pyx file not found: {pyx_path}", file=sys.stderr)
        sys.exit(1)
    if not h_path.exists():
        print(f"Error: common.h not found: {h_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Parsing {pyx_path} ...", file=sys.stderr)
    pyx_classes = parse_pyx(pyx_path)
    print(f"  Found {len(pyx_classes)} classes:", file=sys.stderr)
    for name, cls in pyx_classes.items():
        print(f"    {name}: {len(cls.properties)} properties", file=sys.stderr)

    print(f"Parsing {h_path} ...", file=sys.stderr)
    cpp_structs = parse_common_h(h_path)
    print(f"  Found {len(cpp_structs)} structs:", file=sys.stderr)
    for name, fields in cpp_structs.items():
        print(f"    {name}: {len(fields)} fields", file=sys.stderr)

    # Warn about properties that have no description from either source
    for cls_name, cls in pyx_classes.items():
        cpp_fields = cpp_structs.get(cls_name, {})
        for p in cls.properties:
            cpp = cpp_fields.get(p.name)
            if (cls_name, p.name) in FIELD_DESCRIPTIONS:
                continue
            if not p.docstring and (not cpp or not cpp.comment):
                print(f"  Warning: no description for {cls_name}.{p.name}", file=sys.stderr)

    md = generate_markdown(pyx_classes, cpp_structs, sort_fields=not args.no_sort)

    if args.output == "-":
        sys.stdout.write(md)
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"\nDocumentation written to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
