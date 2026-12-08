"""Core logic of the Local LLM optimization platform: pure functions, no I/O except the two explicit helpers
`load_model_spec` (may download one config.json) and `load_measured` (reads ~/llm-lab/results).

Everything here is an ESTIMATE built on llmlab.vram (exact weight/KV arithmetic + calibrated heuristics for
activations/overhead). Speed numbers are memory-bandwidth rooflines: theoretical upper bounds, not predictions.
"""
from __future__ import annotations

import json
import math
import platform as _platform
from dataclasses import asdict, dataclass

from llmlab import vram
from llmlab.vram import GiB

# Native context (config.json max_position_embeddings) for the built-in examples. HF repos read it live.
NATIVE_CTX = {"Qwen2.5-0.5B": 32768, "Llama-2-7B (MHA)": 4096, "Mistral-7B-v0.1": 32768, "Qwen2.5-7B": 32768,
              "Llama-3.1-8B": 131072, "Qwen2.5-14B": 32768, "Qwen2.5-32B": 32768, "Llama-3.1-70B": 131072,
              "Llama-3.1-405B": 131072, "DeepSeek-V3 (MoE+MLA)": 163840}

GGUF = {"q8_0", "q6_k", "q5_k_m", "q4_k_m", "iq4_xs", "q3_k_m", "q2_k"}
GPU_ONLY = {"fp8", "awq-int4-g128", "gptq-int4-g128", "nf4"}  # CUDA kernels only in the runtimes we cover

# (format, quality tier: 0 = reference ... 5 = large loss, accuracy note). Tiers are a HEURISTIC ordering.
# "+x ppl @ Llama-3-8B" numbers are printed by `llama-quantize --help` (llama.cpp b12952), wikitext-2.
QUANTS = [
    ("bf16", 0, "Reference quality (the checkpoint as trained). 2 bytes/weight."),
    ("fp8", 1, "Near-lossless in published FP8 results for 7B+ models; native FP8 math needs compute "
               "capability >= 8.9 (Ada/Hopper/Blackwell). Verify on your eval set."),
    ("q8_0", 1, "+0.0026 ppl @ Llama-3-8B: indistinguishable from 16-bit in practice."),
    ("q6_k", 2, "+0.0217 ppl @ Llama-3-8B: near-lossless."),
    ("q5_k_m", 2, "+0.0569 ppl @ Llama-3-8B: very small loss."),
    ("q4_k_m", 3, "+0.1754 ppl @ Llama-3-8B: the common 'sweet spot'; small but measurable loss, larger on "
                  "small (<3B) models and on maths/code."),
    ("awq-int4-g128", 3, "Activation-aware 4-bit (arXiv 2306.00978); quality close to GPTQ/Q4_K class."),
    ("gptq-int4-g128", 3, "Second-order 4-bit (arXiv 2210.17323); calibration-set dependent."),
    ("iq4_xs", 3, "Non-linear 4.25 bpw; best with an importance matrix; close to Q4_K_S quality."),
    ("nf4", 3, "bitsandbytes NF4 (QLoRA, arXiv 2305.14314): good for fine-tuning/research, slow for serving."),
    ("q3_k_m", 4, "+0.6569 ppl @ Llama-3-8B: noticeable degradation; use only to fit a bigger model."),
    ("q2_k", 5, "+3.5199 ppl @ Llama-3-8B: severe loss; a smaller model at 4-bit is usually better."),
]
TIER_LABEL = {0: "reference", 1: "near-lossless", 2: "very small loss", 3: "small loss", 4: "noticeable loss",
              5: "severe loss"}
KV_DTYPES = ("fp16", "q8_0", "q4_0")
OS_RESERVE_GIB = 4.0  # heuristic: RAM the OS + apps keep; raise it on a busy desktop
LLAMA_BENCH_TYPE = {"fp16": "f16", "q8_0": "q8_0", "q4_0": "q4_0"}


@dataclass
class Hardware:
    kind: str = "nvidia"                 # nvidia | apple | cpu
    gpu_vram_gib: float = 0.0            # per GPU; for apple: GPU-usable share of unified memory
    n_gpus: int = 1
    gpu_bandwidth_gbs: float | None = None
    ram_gib: float = 32.0
    ram_bandwidth_gbs: float | None = None
    os: str = "linux"                    # linux | windows | wsl | mac
    compute_capability: float | None = None
    name: str = "custom"

    def __post_init__(self):
        if self.kind not in ("nvidia", "apple", "cpu"):
            raise ValueError(f"hardware kind must be nvidia, apple or cpu, not {self.kind!r}")
        if self.kind == "apple" and not self.gpu_vram_gib:
            self.gpu_vram_gib = round(0.7 * self.ram_gib, 1)  # macOS default GPU wired limit ~65-75%
        if self.kind == "cpu":
            self.n_gpus, self.gpu_vram_gib = 0, 0.0
        if self.kind == "nvidia" and self.gpu_vram_gib <= 0:
            raise ValueError("nvidia hardware needs gpu_vram_gib > 0 (or use kind='cpu')")


def detect_hardware(info: dict) -> Hardware:
    """Map llmlab.hardware.collect() output to Hardware. Bandwidths are not detectable: pass them separately."""
    os_name = "wsl" if info.get("is_wsl") else ("windows" if str(info.get("os", "")).startswith("Windows")
                                                  else "mac" if info.get("apple") else "linux")
    ram = info.get("ram_total_gb") or 0.0
    gpus = info.get("nvidia_smi") or []
    if gpus:
        devs = info.get("devices") or []
        cc = float(devs[0]["compute_capability"]) if devs else None
        return Hardware("nvidia", min(g["vram_total_gb"] for g in gpus), len(gpus), None, ram, None, os_name, cc,
                        gpus[0]["name"] + (f" x{len(gpus)}" if len(gpus) > 1 else ""))
    if info.get("apple"):
        return Hardware("apple", 0.0, 1, None, info["apple"].get("unified_memory_gb") or ram, None, "mac", None,
                        info["apple"].get("chip", "Apple"))
    return Hardware("cpu", 0.0, 0, None, ram, None, os_name, None, info.get("cpu", "CPU"))


def load_model_spec(model: str, manual: dict | None = None) -> tuple[vram.ModelSpec, int | None]:
    """Return (spec, native_context). `model` is an EXAMPLES name or a Hugging Face repo id; `manual` = ModelSpec
    fields. A repo id downloads only config.json (cached by huggingface_hub)."""
    if manual:
        return vram.ModelSpec(**manual), manual.get("native_ctx")
    if model in vram.EXAMPLES:
        return vram.EXAMPLES[model], NATIVE_CTX.get(model)
    if "/" not in model:
        raise ValueError(f"unknown model {model!r}: use one of {list(vram.EXAMPLES)} or a HF repo id 'org/name'")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    try:
        path = hf_hub_download(model, "config.json")
    except GatedRepoError as e:
        raise RuntimeError(f"{model} is gated: accept its licence on huggingface.co and run `hf auth login`") from e
    except RepositoryNotFoundError as e:
        raise RuntimeError(f"{model} not found on the Hub (typo, or private repo without a token)") from e
    except Exception as e:  # offline, proxy, DNS...
        raise RuntimeError(f"could not fetch {model}/config.json ({type(e).__name__}: {e}); "
                           "check the network or enter the architecture manually") from e
    cfg = json.loads(open(path, encoding="utf-8").read())
    return vram.from_hf_config(cfg, name=model), cfg.get("text_config", cfg).get("max_position_embeddings")


def _budget(hw: Hardware, mode: str) -> tuple[float, float]:
    """(memory budget GiB, runtime overhead GiB) for a placement mode."""
    usable_ram = max(hw.ram_gib - OS_RESERVE_GIB, 0)
    if mode == "gpu":
        return hw.gpu_vram_gib * max(hw.n_gpus, 1), 0.6 * max(hw.n_gpus, 1)
    if mode == "partial":
        return hw.gpu_vram_gib * hw.n_gpus + usable_ram, 0.6 * hw.n_gpus + 0.3
    return usable_ram, 0.3  # cpu


def _placement(spec, fmt, hw, context, users, kv_dtype):
    """First placement mode whose estimate fits: gpu > partial offload (GGUF only) > cpu (GGUF/bf16)."""
    modes = {"nvidia": ["gpu", "partial", "cpu"], "apple": ["gpu"], "cpu": ["cpu"]}[hw.kind]
    for mode in modes:
        if mode in ("partial", "cpu") and fmt not in GGUF and not (mode == "cpu" and fmt == "bf16"):
            continue
        budget, ov = _budget(hw, mode)
        est = vram.estimate(spec, fmt, context=context, batch=users, kv_dtype=kv_dtype, prefill_chunk=512,
                            runtime_overhead_gib=ov, budget_gib=budget)
        if est.fits:
            return mode, est, budget, ov
    return None, vram.estimate(spec, fmt, context=context, batch=users, kv_dtype=kv_dtype, prefill_chunk=512,
                               budget_gib=_budget(hw, modes[0])[0]), None, None


def gpu_layers(spec, fmt, hw, context, users, kv_dtype) -> int:
    """llama.cpp -ngl estimate for a model that does NOT fit fully: whole layers (weights + their KV) that fit in
    VRAM after the CUDA context, activations and the output head (llama.cpp keeps token_embd on the CPU).
    shortcut: per-layer size is an average; read llama.cpp's load log (or use its --fit) for the exact split."""
    bpw = vram.WEIGHT_FORMATS[fmt].bits_per_weight
    layer_w = vram.weight_bytes(spec, fmt) * (1 - spec.embedding_params / spec.params) / spec.layers
    layer_kv = vram.kv_cache_bytes(spec, context, kv_dtype, users) / spec.layers
    fixed = 0.6 * GiB + vram.activation_bytes(spec, 512, users) + spec.vocab * spec.hidden * bpw / 8
    free = hw.gpu_vram_gib * hw.n_gpus * GiB - fixed
    return max(0, min(spec.layers - 1, int(free // (layer_w + layer_kv))))


def decode_bounds(spec, fmt, hw, mode, context, kv_dtype, ngl=None) -> dict:
    """Theoretical single-stream decode tok/s upper bounds (bytes read per token / bandwidth)."""
    out = {}
    if mode == "cpu":
        if hw.ram_bandwidth_gbs:
            out["cpu"] = vram.decode_tok_s_upper_bound(spec, fmt, context, hw.ram_bandwidth_gbs, kv_dtype)
        return out
    if not hw.gpu_bandwidth_gbs:
        return out
    if mode == "partial":
        if hw.ram_bandwidth_gbs:
            f = ngl / spec.layers
            per_tok = vram.weight_bytes(spec, fmt) * ((spec.active_params or spec.params) / spec.params) \
                + vram.kv_cache_bytes(spec, context, kv_dtype)
            out["partial_offload"] = 1 / (per_tok * f / (hw.gpu_bandwidth_gbs * 1e9)
                                          + per_tok * (1 - f) / (hw.ram_bandwidth_gbs * 1e9))
        return out
    one = vram.decode_tok_s_upper_bound(spec, fmt, context, hw.gpu_bandwidth_gbs, kv_dtype)
    if hw.n_gpus > 1:
        out["layer_split"] = one                       # GPUs take turns: no bandwidth gain for one stream
        out["tensor_parallel_ideal"] = one * hw.n_gpus  # minus all-reduce time (Module 14)
    else:
        out["gpu"] = one
    return out


def runtimes(hw: Hardware, fmt: str, mode: str, users: int, use_case: str) -> list[str]:
    """Rules of thumb from Modules 9 and 16. First entry is the usual first choice."""
    if use_case == "finetune":
        return ["Transformers + PEFT (bitsandbytes NF4 for QLoRA)"] if hw.kind == "nvidia" else \
               ["Transformers + PEFT (MLX-LM on Apple)"]
    if mode == "cpu":
        return ["llama.cpp (CPU, GGUF)", "Ollama"]
    if hw.kind == "apple":
        return ["llama.cpp (Metal, GGUF)", "Ollama", "MLX-LM (convert to MLX 4/8-bit; not this GGUF file)"]
    if mode == "partial":
        return [f"llama.cpp with -ngl (partial offload)", "Ollama (sets num_gpu automatically)"]
    vllm = "vLLM (Linux/WSL2" + (", not native Windows)" if hw.os == "windows" else ")")
    if fmt == "nf4":
        return ["Transformers + bitsandbytes (research / QLoRA; slow for serving)"]
    if fmt in GGUF:
        return (["llama-server -np N (continuous batching)", "Ollama", vllm + " for high concurrency: use AWQ/GPTQ/FP8"]
                if users > 1 else ["llama.cpp / llama-server", "Ollama"])
    return [vllm, "Transformers (research, debugging)"] if users > 1 or fmt != "bf16" else \
           ["Transformers (single user, research)", vllm, "llama.cpp with a BF16/F16 GGUF"]


def kv_table(spec, contexts, users=1) -> list[dict]:
    return [{"context": c, **{f"{d}_gib": round(vram.kv_cache_bytes(spec, c, d, users) / GiB, 3) for d in KV_DTYPES}}
            for c in contexts]


def analyze(spec: vram.ModelSpec, hw: Hardware, context: int = 8192, users: int = 1, kv_dtype: str = "fp16",
            use_case: str = "chat", native_ctx: int | None = None) -> dict:
    """Answer: fit? which quant? KV VRAM? runtime? context? what to benchmark? accuracy trade-offs?"""
    if context < 1 or users < 1:
        raise ValueError("context and users must be >= 1")
    warnings = []
    if native_ctx and context > native_ctx:
        warnings.append(f"context {context} exceeds the model's native {native_ctx} tokens (needs RoPE scaling)")
    if hw.n_gpus > 1 and spec.heads % hw.n_gpus:
        warnings.append(f"{spec.heads} attention heads are not divisible by {hw.n_gpus} GPUs: vLLM tensor "
                        "parallelism will refuse; use pipeline/layer split")
    rows = []
    for fmt, tier, note in QUANTS:
        if hw.kind != "nvidia" and fmt in GPU_ONLY:
            continue
        if fmt == "fp8" and hw.compute_capability is not None and hw.compute_capability < 8.0:
            continue
        mode, est, budget, ov = _placement(spec, fmt, hw, context, users, kv_dtype)
        ngl = gpu_layers(spec, fmt, hw, context, users, kv_dtype) if mode == "partial" else None
        mc = vram.max_context(spec, budget, weight_format=fmt, kv_dtype=kv_dtype, batch=users, prefill_chunk=512,
                              runtime_overhead_gib=ov) if mode else 0
        rows.append({"format": fmt, "tier": tier, "quality": TIER_LABEL[tier], "placement": mode or "does not fit",
                     "weights_gib": round(est.weights_gib, 2), "kv_gib": round(est.kv_cache_gib, 2),
                     "total_gib": round(est.total_gib, 2), "budget_gib": budget and round(budget, 1),
                     "headroom_gib": est.headroom_gib and round(est.headroom_gib, 2), "ngl": ngl,
                     "max_context": min(mc, native_ctx) if native_ctx else mc,
                     "decode_tok_s_upper_bound": {k: round(v, 1) for k, v in
                                                  decode_bounds(spec, fmt, hw, mode, context, kv_dtype, ngl).items()}
                     if mode else {},
                     "runtimes": runtimes(hw, fmt, mode, users, use_case) if mode else [], "accuracy_note": note})
    place_rank = {"gpu": 0, "partial": 1, "cpu": 2, None: 3}
    best_speed = lambda r: max(r["decode_tok_s_upper_bound"].values(), default=0)
    viable = sorted([r for r in rows if r["placement"] != "does not fit"],
                    key=lambda r: (place_rank[r["placement"]], r["tier"], -best_speed(r)))
    rejected = [r for r in rows if r["placement"] == "does not fit"]
    if not (hw.gpu_bandwidth_gbs or hw.ram_bandwidth_gbs):
        warnings.append("no bandwidth given: speed bounds omitted (pass --gpu-bandwidth / --ram-bandwidth)")
    return {"model": {**asdict(spec), "native_ctx": native_ctx}, "hardware": asdict(hw),
            "request": {"context": context, "users": users, "kv_dtype": kv_dtype, "use_case": use_case},
            "quants": viable + rejected,
            "kv_table": kv_table(spec, sorted({2048, 8192, 32768, 131072, context}), users),
            "bench_plan": bench_plan(spec, hw, viable, context, users), "warnings": warnings,
            "answers": answers(spec, hw, viable, context, users, kv_dtype)}


def answers(spec, hw, viable, context, users, kv_dtype) -> dict:
    kvg = vram.kv_cache_bytes(spec, context, kv_dtype, users) / GiB
    if not viable:
        return {"will_it_fit": f"No. Even the smallest format does not fit at {context} tokens x {users} user(s). "
                               "Reduce context, use a smaller model, or add memory.",
                "which_quant": "-", "kv_vram": f"{kvg:.2f} GiB ({kv_dtype})", "which_runtime": "-",
                "what_context": "-", "what_to_benchmark": "-", "accuracy_tradeoffs": "-"}
    gpu = [r for r in viable if r["placement"] == "gpu"]
    top = viable[0]
    fit = (f"Yes, fully in {'unified memory' if hw.kind == 'apple' else 'VRAM'} from {gpu[0]['format']} down "
           f"({len(gpu)} formats)." if gpu else
           f"Only with {top['placement']} placement ({top['format']}" +
           (f", about -ngl {top['ngl']} of {spec.layers} layers on the GPU" if top["ngl"] is not None else "") + ").")
    cheap = min(viable, key=lambda r: r["total_gib"])
    return {
        "will_it_fit": fit,
        "which_quant": f"Highest quality that fits: {top['format']} ({top['quality']}). Ranked list below; pick "
                       "lower bit-widths only to buy context, users or speed you have measured you need.",
        "kv_vram": f"{kvg:.2f} GiB for {context} tokens x {users} user(s) at {kv_dtype}; "
                   f"{vram.kv_cache_bytes(spec, 1, 'fp16') / 2**10:.0f} KiB/token at fp16.",
        "which_runtime": f"{top['runtimes'][0]} (alternatives: {', '.join(top['runtimes'][1:]) or 'none'}).",
        "what_context": f"{top['format']}: up to {top['max_context']} tokens per user"
                        + (f"; {cheap['format']}: up to {cheap['max_context']}" if cheap is not top else "")
                        + f" (memory limit, {users} user(s), KV {kv_dtype}).",
        "what_to_benchmark": "Decode tok/s and TTFT at depth 0 and at your real context, the top 2-3 formats, "
                             "KV f16 vs q8_0; then perplexity/KL-divergence vs a 16-bit baseline (plan below).",
        "accuracy_tradeoffs": " | ".join(f"{r['format']}: {r['accuracy_note']}" for r in viable[:4])
                              + (" Small (<3B) models lose more per bit than these 8B numbers." if spec.params < 3e9
                                 else ""),
    }


def _gguf_path(spec, fmt) -> str:
    from llmlab.paths import gguf_dir
    key = spec.name.lower().split(" ")[0].replace("/", "_")
    hits = [p for p in gguf_dir().glob(f"*{fmt}*.gguf") if key.split("_")[-1] in p.name.lower()] \
        if gguf_dir().exists() else []
    return str(hits[0]) if hits else f"<models>/{spec.name.split('/')[-1]}-{fmt.upper()}.gguf"


def bench_plan(spec, hw, viable, context, users) -> list[dict]:
    exe = ".exe" if hw.os == "windows" else ""
    gguf = [r for r in viable if r["format"] in GGUF][:3]
    plan = []
    for r in gguf:
        ngl = r["ngl"] if r["placement"] == "partial" else (0 if r["placement"] == "cpu" else 99)
        multi = " -sm layer,row -ts 1/1" if hw.n_gpus == 2 else ""
        plan.append({"step": f"speed: {r['format']}", "cmd":
                     f"llama-bench{exe} -m {_gguf_path(spec, r['format'])} -ngl {ngl} -fa on -p 512 -n 128 "
                     f"-d 0,{min(context, r['max_context'] or context)} -ctk f16,q8_0 -ctv f16,q8_0 -r 5 -o jsonl{multi}"})
    if gguf:
        base = _gguf_path(spec, "fp16")
        plan.append({"step": "accuracy baseline (16-bit logits; needs RAM for the fp16 file)", "cmd":
                     f"llama-perplexity{exe} -m {base} -f wiki.test.raw -c 512 --chunks 100 "
                     f"--kl-divergence-base base_logits.kld"})
        plan += [{"step": f"accuracy: {r['format']} vs baseline", "cmd":
                  f"llama-perplexity{exe} -m {_gguf_path(spec, r['format'])} -f wiki.test.raw -c 512 --chunks 100 "
                  f"--kl-divergence-base base_logits.kld --kl-divergence"} for r in gguf]
    plan.append({"step": "end-to-end latency/throughput harness",
                 "cmd": "projects/p5-inference-benchmark/ -- see that project's README for flags"})
    plan.append({"step": "task accuracy (your use case)",
                 "cmd": "modules/12-evaluation/ (quantization evaluation framework) -- see its README for flags"})
    if hw.kind == "nvidia" and users > 1:
        plan.append({"step": "serving throughput (unverified here: vLLM not installed; check `vllm bench serve "
                             "--help` for your version)",
                     "cmd": f"vllm bench serve --model {spec.name} --num-prompts 200 --max-concurrency {users}"})
    return plan


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[f"{prefix}{k}"] = v
    return out


def load_measured(spec_name: str, names=("quant_lab", "inference_benchmark", "eval_framework")) -> dict:
    """Measured records from earlier projects, filtered to this model when the record mentions it."""
    from llmlab.measure import load_results
    key = spec_name.lower().split(" ")[0].split("/")[-1]
    out = {}
    for n in names:
        recs = load_results(n)
        mine = [r for r in recs if key in json.dumps(r.get("config", {})).lower()]
        out[n] = [{"timestamp": r.get("timestamp"), **flatten(r.get("config"), "config."),
                   **flatten(r.get("result"), "result.")} for r in (mine or recs)[-50:]]
    return out


if __name__ == "__main__":  # quick smoke test
    r = analyze(vram.EXAMPLES["Llama-3.1-8B"], Hardware("nvidia", 8, 1, 272, 32, 60, _platform.system().lower()))
    print(json.dumps(r["answers"], indent=1))
    assert math.isfinite(r["quants"][0]["total_gib"])
