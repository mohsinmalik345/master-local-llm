# Progress tracker

Two uses: **learners** tick the "Done" column; **maintainers** read the authoring status, which is honest about
what was and was not run on the reference machine (RTX 1000 Ada Laptop 6 GiB, Windows 11, torch 2.8.0+cu128,
llama.cpp b12952). `python -m pytest tests -q` → **102 passed** (CPU-only, ~5 s) at the time of writing.

Status legend: ✅ written and code run on the reference machine · ◐ written, some code/experiments not run
(marked "not yet run on the reference machine" in the lesson) · 🔒 needs hardware/software the reference
machine lacks (commands from official docs, unverified).

Content was written with AI assistance. A final review pass (2026-12-07) read every lesson, recomputed worked
numbers, checked APIs/flags against the installed packages and llama.cpp b12952 `--help`, re-ran CPU-only scripts,
and fixed ~50 small errors. GPU outputs were checked for consistency, not re-measured. Report errors you find.

## Modules

| Module | Lessons | Status | Gaps |
|---|---|---|---|
| 01 LLM fundamentals | 1.1–1.6 | ✅ | — |
| 02 Transformer architecture | 2.1–2.6 | ◐ | `prefill_vs_decode.py --attn sdpa_repeat_kv` not run |
| 03 GPU architecture & memory | 3.1–3.5 | ✅ | — |
| 04 Numerical precision | 4.1–4.3 | ✅ | `accumulation_demo.py` §3–4 unseeded: your numbers will differ from the lesson |
| 05 Quantization | 5.1–5.7 | ◐ | 5.7 eval runs not run; Quanto int4 / GPTQModel / llm-compressor blocked on Windows (need C++ build tools); EXL2/EXL3 🔒 |
| 06 VRAM calculation | 6.1–6.4 | ✅ | — |
| 07 KV cache | 7.1–7.5 | ✅ | vLLM flags 🔒; torch.compile + StaticCache needs Triton (🔒 on Windows) |
| 08 Inference optimization | 8.1–8.5 | ◐ | 8.4 draft-model speculation rows are noise-level; 8.5 `evidence_table.py` not run |
| 09 Runtimes | 9.1–9.6 | ◐ | vLLM / SGLang 🔒 (Linux/WSL2); 9.1 §6 VRAM reconciliation ignores CPU-resident embedding and undercounts compute buffer |
| 10 Loading models | 10.1–10.4 | ✅ | — |
| 11 Fine-tuning | 11.1–11.4 | ◐ | `merge_adapter.py`, `export_gguf.py` not run |
| 12 Evaluation | 12.1–12.4 | ◐ | `likelihood_demo.py` not run (encoding crash fixed); lm-eval, IFEval, NIAH ≥ 8k (OOM), GGUF quant KL not run |
| 13 Performance engineering | 13.1–13.4 | ◐ | 13.1 quant table uses older numbers; 13.3 no Nsight Compute output (needs admin counters); 13.3 nsys output doesn't match the command shown |
| 14 Multi-GPU | 14.1–14.4 | ◐ | single-GPU machine: TP is simulated; NCCL / vLLM multi-GPU 🔒 |
| 15 Deployment | 15.1–15.5 | ◐ | short lessons; Docker not run |
| 16 Selection | 16.1–16.2 | ◐ | 16.2 `-ngl` sweep not run (points to lesson 3.5 data) |

## Projects

| Project | Status | Gaps |
|---|---|---|
| P1 Basic runner | ✅ | saved run slower than lesson numbers (machine load) |
| P2 Quantization lab | ◐ | GGUFs built; `gguf_quant_eval.py --steps eval`, `hf_quant_eval.py`, `report.py` not run |
| P3 VRAM calculator | ✅ | — |
| P4 KV-cache experiment | ◐ | `report.py` plot not run |
| P5 Inference benchmark | ◐ | vLLM 🔒; "batching stops helping past 2" conflicts with 8.2's batched-bench result (likely HTTP overhead) |
| P6 Limited-GPU optimization | ◐ | llama.cpp memory columns read 0; k8v4 config and `report.py` not run |
| P7 Local LLM API | ◐ | unit tests pass; never run end-to-end against llama-server; Docker not run. **Not hardened for a network:** no auth if `P7_API_KEYS` empty, `/metrics` unauthenticated, no request-size limits, no 401 rate limit, upstream errors leak to clients |
| P8 Dashboard | ◐ | Streamlit app not started on the reference machine; GGUF TTFT includes ~0.2 s client overhead |
| Final optimization platform | ✅ | CLI scenarios run; Streamlit started headless |

## Known issues in shared code

- `llmlab.vram.weight_bytes`: Q4_K_M is ~38 % low (Q8_0 ~22 %) for small tied-embedding GGUFs such as Qwen2.5-0.5B.
- `llmlab.vram.activation_bytes`: ~17× below llama.cpp's real compute buffer (per-micro-batch logits not counted).
- `estimate(runtime_overhead_gib=0.6)` default is low; ~0.95 GiB measured on the reference machine. Calibrate (Module 6).
- `from_hf_config` overcounts DeepSeek-V3 (705 B vs 671 B).
- Transformers 5.x on Windows: `device_map` may try hub kernels that need Triton → `use_kernels=False` / `USE_HUB_KERNELS=0`.
- Windows torch wheel has no FlashAttention: GQA SDPA falls back to the O(n²) math kernel at long context.
- `modules/06-vram-calculation/code/calibrate_transformers.py` still passes `past_key_values=` (deprecated in 5.x; works with a warning).
- Version numbers for external tools (vLLM, SGLang, TRT-LLM, GPTQModel, llm-compressor) could not be verified offline.
- Transformers fp8 `QuantizedCache` overflows to NaN on the lab model.

## Learner checklist

| Item | Done |
|---|---|
| Environment set up, `pytest tests -q` passes | ☐ |
| Hardware profile filled in (HARDWARE_PROFILING.md §2) | ☐ |
| Modules 01–16 (tick per lesson as you go) | ☐ |
| Projects P1–P8 | ☐ |
| Final optimization platform | ☐ |
