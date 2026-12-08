"""Fast CPU-only tests for Module 9/10 and Projects P1/P5 helpers (no model loads, no network, no GPU).
Run: ~/llm-lab/venv/Scripts/python -m pytest tests/test_runtimes.py -q"""
import importlib.util
import json
import pickle
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
M09 = ROOT / "modules" / "09-runtimes" / "code"
M10 = ROOT / "modules" / "10-loading-models" / "code"
sys.path.insert(0, str(M09))


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


rc = load(M09 / "runtime_clients.py", "runtime_clients")
sim = load(M09 / "paged_kv_sim.py", "paged_kv_sim")
bench = load(ROOT / "projects" / "p5-inference-benchmark" / "bench.py", "p5_bench")
runner = load(ROOT / "projects" / "p1-basic-runner" / "runner.py", "p1_runner")
stack = load(M10 / "choose_stack.py", "choose_stack")
pdemo = load(M10 / "pickle_safety_demo.py", "pickle_safety_demo")
inspect_files = load(M10 / "inspect_model_files.py", "inspect_model_files")


def test_parse_sse_line():
    assert rc.parse_sse_line('data: {"choices": [{"delta": {"content": "Hi"}}]}')["choices"][0]["delta"]["content"] == "Hi"
    assert rc.parse_sse_line("data: [DONE]") is None
    assert rc.parse_sse_line(": keep-alive") is None
    assert rc.parse_sse_line("") is None


def test_decode_rate_excludes_first_token():
    assert rc._decode_rate(11, 1.0, 2.0) == pytest.approx(10.0)
    assert rc._decode_rate(1, 1.0, 2.0) is None
    assert rc._decode_rate(5, None, 2.0) is None


def test_messages_have_explicit_system():
    m = rc.messages_for("hello")
    assert m[0]["role"] == "system" and m[1] == {"role": "user", "content": "hello"}


def test_mean_sd_and_summarize():
    assert bench.mean_sd([1.0, 3.0]) == (2.0, pytest.approx(2 ** 0.5))
    assert bench.mean_sd([5.0]) == (5.0, 0.0)
    assert bench.mean_sd([None]) == (None, None)
    g = lambda ttft, n, total: rc.GenResult("x", "", 10, n, ttft, 100.0, total)  # noqa: E731
    reps = [([g(0.1, 64, 1.0), g(0.3, 64, 2.0)], 2.0), ([g(0.2, 64, 1.0), g(0.2, 64, 1.0)], 1.0)]
    s = bench.summarize(reps)
    assert s["ttft_s_mean"] == pytest.approx(0.2)          # per-rep means 0.2 and 0.2
    assert s["aggregate_tok_s_mean"] == pytest.approx((64 + 128) / 2)  # 128/2=64 and 128/1=128
    assert s["latency_s_mean"] == pytest.approx(1.25)


def test_paged_beats_contiguous_and_static():
    reqs = sim.workload(60, 2048, seed=1)
    cap = 2048 * 8
    r = {m: sim.simulate(reqs, cap, 2048, m) for m in ("static", "continuous", "paged")}
    assert r["static"]["steps"] >= r["continuous"]["steps"] >= r["paged"]["steps"]
    assert r["paged"]["mean_batch"] > r["continuous"]["mean_batch"]
    assert r["continuous"]["mean_batch"] <= 8  # contiguous reservation caps concurrency at cap / max_len


def test_simulation_conserves_work():
    reqs = [sim.Req(10, 5), sim.Req(10, 3)]
    r = sim.simulate(reqs, 10_000, 64, "continuous")
    assert r["steps"] == 5 and r["mean_batch"] == pytest.approx(8 / 5)


def test_runner_sampling_kwargs_override_repo_defaults():
    g = runner.sampling_kwargs({"temperature": 0.0, "top_p": 1.0})
    assert g["do_sample"] is False and g["repetition_penalty"] == 1.0
    s = runner.sampling_kwargs({"temperature": 0.7, "top_p": 0.9})
    assert s["do_sample"] is True and s["temperature"] == 0.7


def test_runner_config_cli_overrides(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"max_new_tokens": 10, "prompts": ["a"]}))
    c = runner.load_config(["--config", str(cfg), "--max-new-tokens", "5"])
    assert c["max_new_tokens"] == 5 and c["prompts"] == ["a"]
    with pytest.raises(SystemExit):
        runner.load_config(["--temperature", "-1"])


def test_choose_stack_rules():
    ex = stack.EXAMPLES
    small = stack.recommend(ex["Qwen2.5-0.5B"], 6, 32)
    assert small["format"] == "fp16" and "llama.cpp" in small["engine"]
    eight = stack.recommend(ex["Llama-3.1-8B"], 6, 32)
    assert eight["format"] in ("q4_k_m", "q3_k_m")
    server = stack.recommend(ex["Qwen2.5-7B"], 24, 64, os_name="linux", users=16)
    assert server["engine"].startswith("vLLM")
    kv_bound = stack.recommend(ex["Qwen2.5-32B"], 24, 32, os_name="linux", users=20, context=8192)
    assert kv_bound["format"] is None and "KV cache" in kv_bound["note"]


def test_pickle_scan_flags_non_tensor_globals():
    data = pickle.dumps({"x": pdemo.Payload()}, protocol=4)
    names = pdemo.globals_in_pickle(data)
    assert "builtins.print" in names


def test_safetensors_header_reader(tmp_path):
    header = json.dumps({"w": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}}).encode()
    f = tmp_path / "m.safetensors"
    f.write_bytes(struct.pack("<Q", len(header)) + header + bytes(12))
    h = inspect_files.read_safetensors_header(f)
    assert h["w"]["shape"] == [2, 3] and inspect_files.DTYPE_BYTES[h["w"]["dtype"]] == 2
