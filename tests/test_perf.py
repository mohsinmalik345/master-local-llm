"""Fast CPU-only tests for Module 8, Module 13 and Project 6 code. Run: python -m pytest tests/test_perf.py -q"""
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
M08 = ROOT / "modules" / "08-inference-optimization" / "code"
M13 = ROOT / "modules" / "13-performance-engineering" / "code"
P6 = ROOT / "projects" / "p6-limited-gpu-optimization"


def load(path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


# ---------- Module 8 ----------

@pytest.mark.parametrize("causal", [False, True])
def test_tiled_attention_equals_naive(causal):
    ta = load(M08 / "tiled_attention.py")
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 70, 16) for _ in range(3))
    ref = ta.naive_attention(q, k, v, causal)
    assert torch.allclose(ta.tiled_attention(q, k, v, causal, 16, 32), ref, atol=1e-5)
    # decode step: 1 query against all keys
    assert torch.allclose(ta.tiled_attention(q[:, :, -1:], k, v, causal, 8, 8),
                          ta.naive_attention(q[:, :, -1:], k, v, causal), atol=1e-5)


def test_online_softmax():
    ta = load(M08 / "tiled_attention.py")
    x = torch.tensor([3.0, 1.0, 8.0, 0.5, -4.0])
    assert torch.allclose(ta.online_softmax_1d(x, 2), torch.softmax(x, 0), atol=1e-6)


def test_paged_kv_matches_contiguous_and_shares_prefix():
    pk = load(M08 / "paged_kv.py")
    torch.manual_seed(0)
    pool = pk.BlockPool(32, 4, 1, 8)
    s, ks, vs = pk.Sequence(pool), [], []
    for t in range(10):
        k, v = torch.randn(1, 8), torch.randn(1, 8)
        s.append(t, k, v)
        ks.append(k)
        vs.append(v)
    gk, gv = s.gather()
    assert torch.equal(gk, torch.stack(ks)) and len(s.table) == 3
    b = pk.Sequence(pool)
    assert b.adopt_prefix(list(range(8)) + [99]) == 8          # two full blocks of 4 reused
    assert pool.ref[s.table[0]] == 2
    w = pk.waste_report([5, 16, 17], 16, 64)
    assert w["paged_slots"] == 16 + 16 + 32 and w["contiguous_slots"] == 192


def test_batching_simulator_continuous_beats_static_and_conserves_tokens():
    bs = load(M08 / "batching_simulator.py")
    cost = bs.Cost()
    base = bs.make_workload(60, 20.0, seed=1)
    st = bs.simulate_static(bs.fresh(base), cost, 8)
    reqs = bs.fresh(base)
    co = bs.simulate_continuous(reqs, cost, 8)
    assert co["throughput_tok_s"] > st["throughput_tok_s"]
    assert all(len(r.token_times) == r.output for r in reqs)   # every output token emitted exactly once
    ch = bs.simulate_continuous(bs.fresh(base), cost, 8, chunk=256)
    assert ch["itl_ms_p99"] <= co["itl_ms_p99"] + 1e-9
    paged = bs.simulate_continuous(bs.fresh(base), cost, 64, 256, 8192, "paged")
    reserve = bs.simulate_continuous(bs.fresh(base), cost, 64, 256, 8192, "reserve", 2048)
    assert paged["peak_running"] > reserve["peak_running"] == 4


def test_speculative_math():
    sp = load(M08 / "speculative.py")
    assert sp.expected_tokens(0.0, 4) == 1.0
    assert sp.expected_tokens(1.0, 4) == 5.0
    assert sp.expected_tokens(0.8, 4) == pytest.approx((1 - 0.8 ** 5) / 0.2)
    assert sp.speedup(0.8, 4, 0.0) == pytest.approx(sp.expected_tokens(0.8, 4))
    for a in (0.3, 0.66, 0.93):
        assert sp.alpha_from_tokens_per_pass(sp.expected_tokens(a, 4), 4) == pytest.approx(a, abs=1e-6)


# ---------- Module 13 ----------

def test_roofline_formulas():
    rf = load(M13 / "roofline.py")
    assert rf.gemm_ai(1, 8960, 1536) == pytest.approx(1.0, rel=0.01)
    assert rf.gemm_ai(4096, 8960, 1536) == pytest.approx(993.3, rel=0.01)
    assert rf.gemm_ai(1, 8960, 1536, w_bytes=0.5) > 3.5
    assert rf.decode_attention_ai(12, 2) == 6.0
    assert rf.ridge_point(20.0, 200.0) == 100.0
    assert rf.attainable_tflops(10, 20.0, 200.0) == 2.0 and rf.attainable_tflops(1000, 20.0, 200.0) == 20.0


def test_bench_summarize_ci():
    bm = load(M13 / "bench_methodology.py")
    r = bm.summarize([10.0, 12.0, 11.0, 13.0, 9.0])
    assert r["median"] == 11.0 and r["mean"] == 11.0
    assert r["ci95"] == pytest.approx(2.776 * math.sqrt(2.5) / math.sqrt(5), rel=1e-6)


def test_diagnose_verdicts():
    dg = load(M13 / "diagnose.py")
    first = lambda m: dg.diagnose(m)[0][0]  # noqa: E731
    assert first({"device": "cuda", "offload_frac": 0.5, "pcie_gbs": 8}).startswith("PCIe")
    assert first({"device": "cuda", "vram_frac": 0.95}).startswith("VRAM")
    assert first({"device": "cuda", "busy_frac": 0.3, "decode_bw_frac": 0.2}).startswith("Runtime overhead")
    v = [x for x, _ in dg.diagnose({"device": "cuda", "busy_frac": 0.9, "decode_bw_frac": 0.7, "kv_slowdown": 1.0})]
    assert v == ["Memory bandwidth (decode at the roofline)"]
    assert any(x.startswith("KV") for x, _ in dg.diagnose({"device": "cuda", "kv_slowdown": 2.0}))
    assert first({"device": "cpu"}) == "CPU"
    assert first({}) == "No dominant bottleneck found"


# ---------- Project 6 ----------

def test_p6_llama_log_parsing_and_windows():
    cm = load(P6 / "common.py")
    log = """load_tensors:        CUDA0 model buffer size =     0.00 MiB
sched_reserve:      CUDA0 compute buffer size =   299.75 MiB
load_tensors:        CUDA0 model buffer size =   934.70 MiB
load_tensors:   CPU_Mapped model buffer size =   125.00 MiB
llama_kv_cache:      CUDA0 KV buffer size =   112.00 MiB
sched_reserve:      CUDA0 compute buffer size =   299.75 MiB
sched_reserve:  CUDA_Host compute buffer size =    12.01 MiB
Final estimate: PPL = 9.8765 +/- 0.12345"""
    b = cm.parse_llama_buffers(log)
    assert b["cuda0_model"] == 934.70 and b["cuda0_kv"] == 112.0 and b["host_compute"] == 12.01
    assert b["cpu_mapped_model"] == 125.0
    assert b["gpu_total_mib"] == pytest.approx(934.70 + 112.0 + 299.75)
    assert cm.parse_llama_ppl(log) == 9.8765
    w = cm.ppl_windows(2000, 512, 40)
    assert w == [(0, 512), (512, 1024), (1024, 1536)]
