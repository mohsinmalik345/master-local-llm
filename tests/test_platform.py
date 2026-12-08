"""Fast CPU-only tests for the final project's core logic (no network, no model loads)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "projects" / "final-optimization-platform"))
import platform_core as pc  # noqa: E402
from llmlab import vram  # noqa: E402

L8 = vram.EXAMPLES["Llama-3.1-8B"]
GPU8 = pc.Hardware("nvidia", 8, 1, 272, 32, 60, "linux", 8.9)


def by_fmt(r):
    return {q["format"]: q for q in r["quants"]}


def test_detect_hardware_variants():
    nv = pc.detect_hardware({"os": "Windows-11", "ram_total_gb": 31.6, "nvidia_smi": [
        {"name": "RTX", "vram_total_gb": 6.0}], "devices": [{"compute_capability": "8.9"}]})
    assert (nv.kind, nv.gpu_vram_gib, nv.n_gpus, nv.os, nv.compute_capability) == ("nvidia", 6.0, 1, "windows", 8.9)
    mac = pc.detect_hardware({"os": "macOS", "ram_total_gb": 32, "apple": {"chip": "M2", "unified_memory_gb": 32}})
    assert mac.kind == "apple" and mac.gpu_vram_gib == pytest.approx(22.4)
    cpu = pc.detect_hardware({"os": "Linux", "is_wsl": True, "ram_total_gb": 32})
    assert (cpu.kind, cpu.n_gpus, cpu.os) == ("cpu", 0, "wsl")
    with pytest.raises(ValueError):
        pc.Hardware("tpu")


def test_8b_on_8gib_fit_and_ranking():
    r = pc.analyze(L8, GPU8, context=16384)
    q = by_fmt(r)
    assert q["q4_k_m"]["placement"] == "gpu" and q["bf16"]["placement"] != "gpu"
    assert q["q4_k_m"]["kv_gib"] == 2.0  # 128 KiB/token * 16384
    gpu = [x for x in r["quants"] if x["placement"] == "gpu"]
    assert r["quants"][: len(gpu)] == gpu                          # full-GPU placements are ranked first
    assert [x["tier"] for x in gpu] == sorted(x["tier"] for x in gpu)
    assert r["answers"]["will_it_fit"].startswith("Yes")
    for x in gpu:  # max_context really is the memory limit
        assert vram.estimate(L8, x["format"], context=x["max_context"], prefill_chunk=512,
                             budget_gib=8).fits


def test_partial_offload_bounds():
    r = pc.analyze(L8, GPU8, context=16384)
    q8 = by_fmt(r)["q8_0"]
    assert q8["placement"] == "partial" and 0 < q8["ngl"] < L8.layers
    cpu_only = vram.decode_tok_s_upper_bound(L8, "q8_0", 16384, 60)
    gpu_only = vram.decode_tok_s_upper_bound(L8, "q8_0", 16384, 272)
    assert cpu_only < q8["decode_tok_s_upper_bound"]["partial_offload"] < gpu_only


def test_cpu_only_excludes_gpu_formats():
    r = pc.analyze(L8, pc.Hardware("cpu", ram_gib=32, ram_bandwidth_gbs=60))
    fmts = {q["format"] for q in r["quants"]}
    assert not fmts & pc.GPU_ONLY
    assert all(q["placement"] in ("cpu", "does not fit") for q in r["quants"])
    assert "llama.cpp" in r["quants"][0]["runtimes"][0]


def test_multi_gpu_bounds_and_head_warning():
    hw = pc.Hardware("nvidia", 24, 2, 1000, 64, 80, "linux", 8.9)
    r = pc.analyze(vram.EXAMPLES["Llama-3.1-70B"], hw, context=8192)
    b = by_fmt(r)["q4_k_m"]["decode_tok_s_upper_bound"]
    assert b["tensor_parallel_ideal"] == pytest.approx(2 * b["layer_split"], rel=1e-3)
    r2 = pc.analyze(vram.EXAMPLES["Qwen2.5-0.5B"], pc.Hardware("nvidia", 8, 4, 300, 32, 60, "linux", 8.9))
    assert any("not divisible" in w for w in r2["warnings"])


def test_nothing_fits_and_native_ctx_warning():
    r = pc.analyze(vram.EXAMPLES["Llama-3.1-405B"], pc.Hardware("nvidia", 6, 1, 134, 8, 50, "windows", 8.9))
    assert r["answers"]["will_it_fit"].startswith("No")
    r = pc.analyze(L8, GPU8, context=200_000, native_ctx=131072)
    assert any("exceeds" in w for w in r["warnings"])


def test_bench_plan_and_runtime_rules():
    plan = pc.analyze(L8, GPU8, context=8192, users=4)["bench_plan"]
    cmds = " ".join(s["cmd"] for s in plan)
    assert "llama-bench" in cmds and "-fa on" in cmds and "--kl-divergence" in cmds and "vllm bench serve" in cmds
    assert "vLLM" in pc.runtimes(GPU8, "awq-int4-g128", "gpu", 8, "serve")[0]
    win = pc.Hardware("nvidia", 8, 1, 272, 32, 60, "windows")
    assert "not native Windows" in pc.runtimes(win, "fp8", "gpu", 8, "serve")[0]
    assert "llama.cpp" in pc.runtimes(pc.Hardware("apple", ram_gib=32), "q4_k_m", "gpu", 1, "chat")[0]


def test_model_spec_loading_and_measured(tmp_path, monkeypatch):
    spec, ctx = pc.load_model_spec("Llama-3.1-8B")
    assert spec is L8 and ctx == 131072
    manual = {"name": "toy", "params": 1e9, "layers": 16, "hidden": 2048, "heads": 16, "kv_heads": 4,
              "head_dim": 128, "vocab": 32000}
    assert pc.load_model_spec("x", manual)[0].layers == 16
    with pytest.raises(ValueError):
        pc.load_model_spec("not-a-model")
    monkeypatch.setenv("LLM_LAB_HOME", str(tmp_path))
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "quant_lab.jsonl").write_text(json.dumps(
        {"timestamp": "t", "config": {"model": "meta/Llama-3.1-8B", "quant": "q4_k_m"},
         "result": {"ppl": 6.5, "nested": {"x": 1}, "list": [1]}}) + "\n")
    m = pc.load_measured("Llama-3.1-8B")
    assert m["quant_lab"][0]["result.nested.x"] == 1 and "result.list" not in m["quant_lab"][0]
    assert m["inference_benchmark"] == []


def test_streamlit_app_renders_headless():
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    at = AppTest.from_file(str(Path(pc.__file__).with_name("app.py")), default_timeout=60).run()
    assert not at.exception and not at.error
    assert at.markdown[0].value.startswith("**Will it fit?**")
