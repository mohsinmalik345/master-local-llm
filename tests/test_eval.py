"""Fast CPU tests for Module 12's evalkit (metrics + statistics) and the P8 dashboard data layer."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules" / "12-evaluation" / "code"))
sys.path.insert(0, str(ROOT / "projects" / "p8-dashboard"))

import evalkit as ek  # noqa: E402
import dashboard_data as dd  # noqa: E402


# ------------------------------------------------------------------------------------------- metrics
def test_exact_match_and_f1():
    assert ek.exact_match("The Eiffel Tower!", "eiffel tower") == 1.0
    assert ek.exact_match("Paris", "London") == 0.0
    assert ek.token_f1("the cat sat", "cat sat down") == pytest.approx(0.8)  # P=2/2, R=2/3
    assert ek.token_f1("", "") == 1.0 and ek.token_f1("x", "") == 0.0


def test_answer_extraction():
    assert ek.extract_gsm8k_gold("blah\n#### 1,234") == "1234"
    assert ek.extract_last_number("so 3 + 4 = 7. The answer is $18.") == "18"
    assert ek.extract_last_number("first 5 then 12.50") == "12.5"
    assert ek.extract_last_number("no digits") is None
    assert ek.extract_choice("Answer: (C) because") == "C"
    assert ek.extract_choice("I think") is None


# ---------------------------------------------------------------------------------------- statistics
def test_wilson_ci_known_values():
    lo, hi = ek.wilson_ci(1, 1)
    assert lo == pytest.approx(0.2065, abs=1e-3) and hi == 1.0
    lo, hi = ek.wilson_ci(70, 100)
    assert (lo, hi) == pytest.approx((0.6041, 0.7810), abs=1e-3)
    assert ek.wilson_ci(0, 0) == (0.0, 1.0)


def test_mcnemar_exact():
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 10          # B fixes 10 items, breaks none
    r = ek.mcnemar_exact(a, b)
    assert r["b_only"] == 10 and r["a_only"] == 0
    assert r["p_value"] == pytest.approx(2 / 2**10)
    assert ek.mcnemar_exact(a, a)["p_value"] == 1.0
    with pytest.raises(ValueError):
        ek.mcnemar_exact([True], [True, False])


def test_bootstrap_and_sample_size():
    lo, hi = ek.bootstrap_ci([1.0] * 50 + [0.0] * 50, n_boot=500)
    assert lo < 0.5 < hi
    assert ek.sample_size_for_margin(0.5, 0.05) == 385
    d = ek.paired_bootstrap_diff([0, 0, 1, 1], [1, 1, 1, 1], n_boot=200)
    assert d["diff"] == 0.5


def test_sliding_window_scores_each_token_once():
    torch = pytest.importorskip("torch")

    class Uniform(torch.nn.Module):  # p(token) = 1/V everywhere -> NLL per token = ln V
        def forward(self, input_ids):
            return type("O", (), {"logits": torch.zeros(*input_ids.shape, 10)})()

    ids = list(range(10)) * 10
    for window, stride in [(16, 16), (16, 4), (32, 8)]:
        nll, n = ek.sliding_window_nll(Uniform(), ids, window, stride, device="cpu")
        # overlapping windows score every token but the first; disjoint ones also skip each chunk's first token
        assert n == (len(ids) - 1 if stride < window else len(ids) - len(range(0, len(ids) - 1, stride)))
        assert nll / n == pytest.approx(torch.log(torch.tensor(10.0)).item(), rel=1e-5)
    nll, n = ek.chunked_second_half_nll(Uniform(), ids, ctx=20, device="cpu")
    assert n == 5 * (20 - 10 - 1)


# ----------------------------------------------------------------------------------- dashboard data
def _write(path: Path, records, junk=False):
    lines = [json.dumps(r) for r in records]
    if junk:
        lines.append('{"timestamp": "2026-12-04", "config": {"model": "x"')  # truncated write
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_all_handles_missing_partial_and_unknown(tmp_path):
    _write(tmp_path / "eval_framework.jsonl", [
        {"config": {"model": "m", "quant": "q4_k_m", "runtime": "llama.cpp"},
         "result": {"accuracy": 0.5, "vram_gib": 1.2, "ttft_ms": 50, "weird_metric": 3},
         "hardware": {"devices": [{"name": "GPU-X"}]}},
        {"config": {"model": "m", "precision": "bf16", "backend": "hf"},
         "result": {"accuracy": 0.55, "peak_alloc_gib": 1.5, "decode_tok_s": 40}},
    ], junk=True)
    _write(tmp_path / "inference_benchmark.jsonl", [
        {"config": {"backend": "ollama", "model": "m"}, "result": {"ttft_s_mean": 0.1, "decode_tok_s_mean": 99}}])
    df, status = dd.load_all(tmp_path)
    assert status["eval_framework"] == {"records": 2, "malformed_lines": 1, "found": True}
    assert status["quant_lab"]["found"] is False and status["quant_lab"]["records"] == 0
    assert len(df) == 3
    ev = df[df.source == "eval_framework"].reset_index(drop=True)
    assert list(ev["quant"]) == ["q4_k_m", "bf16"]
    assert list(ev["runtime"]) == ["llama.cpp", "hf"]
    assert ev.loc[0, "ttft_s"] == pytest.approx(0.05)          # ms -> s
    assert ev.loc[1, "vram_gib"] == pytest.approx(1.5)         # alias
    assert ev.loc[0, "result.weird_metric"] == 3               # unknown keys kept
    assert ev.loc[0, "gpu"] == "GPU-X"
    ib = df[df.source == "inference_benchmark"].iloc[0]
    assert ib["tok_s"] == 99 and ib["runtime"] == "ollama"


def test_load_all_empty_dir(tmp_path):
    df, status = dd.load_all(tmp_path)
    assert df.empty and all(not s["found"] for s in status.values())


def test_pareto_front():
    df = pd.DataFrame({"quant": ["a", "b", "c", "d"], "vram_gib": [1.0, 2.0, 3.0, 2.5],
                       "quality": [0.40, 0.50, 0.52, 0.45], "ppl": [20, 15, 14, 16], "tok_s": [100, 80, 60, 90]})
    assert list(dd.pareto_front(df, "vram_gib", "quality")["quant"]) == ["a", "b", "c"]   # d dominated by b
    assert list(dd.pareto_front(df, "vram_gib", "ppl")["quant"]) == ["a", "b", "c"]       # ppl: lower is better
    assert list(dd.pareto_front(df, "tok_s", "quality")["quant"]) == ["a", "d", "b", "c"]  # speed: higher is better
    assert dd.pareto_front(df.assign(quality=None), "vram_gib", "quality").empty


def test_bundled_sample_loads():
    df, status = dd.load_all(ROOT / "projects" / "p8-dashboard" / "sample_results")
    assert not df.empty and status["eval_framework"]["records"] > 0
