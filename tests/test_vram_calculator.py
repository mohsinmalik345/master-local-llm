"""Tests for the pure functions of the P3 VRAM calculator (no network, no GPU)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "projects" / "p3-vram-calculator"))
import vram_calc  # noqa: E402

from llmlab import vram  # noqa: E402

QWEN05 = {"model_type": "qwen2", "hidden_size": 896, "intermediate_size": 4864, "num_attention_heads": 14,
          "num_hidden_layers": 24, "num_key_value_heads": 2, "vocab_size": 151936, "tie_word_embeddings": True,
          "max_position_embeddings": 32768}


def test_kv_aliases():
    assert vram_calc.kv_name("f16") == "fp16"
    assert vram_calc.kv_name("fp8_e4m3") == "fp8"
    assert vram_calc.kv_name("q4_0") == "q4_0"
    with pytest.raises(Exception):
        vram_calc.kv_name("int3")


def test_manual_spec_matches_example_and_estimate():
    a = vram_calc.build_parser().parse_args(
        "estimate --params 8.03e9 --layers 32 --hidden 4096 --heads 32 --kv-heads 8 --vocab 128256 "
        "--intermediate 14336 --weights q4_k_m --context 8192".split())
    spec, cfg = vram_calc.spec_from_args(a)
    assert cfg is None and spec.head_dim == 128
    row = vram_calc.estimate_row(spec, "q4_k_m", "fp16", 8192, sequences=4, budget_gib=16)
    # 4 sequences x 8192 tokens x 128 KiB/token = 4 GiB of KV, exactly
    assert row["kv_gib"] == pytest.approx(4.0)
    assert row["weights_gib"] == pytest.approx(vram.weight_bytes(vram.EXAMPLES["Llama-3.1-8B"], "q4_k_m") / 2**30)
    assert row["fits"] and row["headroom_gib"] == pytest.approx(16 - row["total_gib"])
    assert vram.estimate(spec, "q4_k_m", context=row["max_context"], batch=4, prefill_chunk=512, budget_gib=16).fits


def test_missing_manual_args_is_a_clear_error():
    a = vram_calc.build_parser().parse_args(["estimate", "--layers", "32"])
    with pytest.raises(vram_calc.ConfigError, match="--params"):
        vram_calc.spec_from_args(a)


def test_config_file_and_compare(tmp_path):
    p = tmp_path / "config.json"
    p.write_text(__import__("json").dumps(QWEN05))
    a = vram_calc.build_parser().parse_args(["compare", "--config", str(p)])
    spec, cfg = vram_calc.spec_from_args(a)
    rows = vram_calc.compare_rows(spec, ["bf16", "q4_k_m"], ["fp16", "q8_0"], [1024, 4096], budget_gib=6)
    assert len(rows) == 8
    # KV at 4096 tokens fp16: 2 x 24 x 4096 x 2 x 64 x 2 bytes = 48 MiB
    r = next(r for r in rows if r["weights"] == "bf16" and r["kv_dtype"] == "fp16" and r["context"] == 4096)
    assert r["kv_gib"] * 1024 == pytest.approx(48.0)
    md = vram_calc.to_markdown(rows)
    assert md.count("\n") == len(rows) + 1 and "| bf16 | fp16 | 4096 |" in md
    csv_text = vram_calc.to_csv(rows)
    assert csv_text.splitlines()[0].startswith("weights,kv_dtype,context")
    assert len(csv_text.splitlines()) == 9


def test_main_returns_error_code_without_source(capsys):
    assert vram_calc.main(["estimate"]) == 2
    assert "missing" in capsys.readouterr().err
