"""Fast CPU tests for Module 11 helpers (no model download)."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "modules" / "11-fine-tuning" / "code"))

from lora_from_scratch import ALL_LINEAR, QWEN25_05B, LoRALinear, lora_param_formula  # noqa: E402
from training_memory import training_memory  # noqa: E402
from llmlab.vram import EXAMPLES  # noqa: E402


def test_lora_linear_starts_at_base_and_merges():
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 8)
    lin = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(3, 16)
    assert torch.equal(lin(x), base(x))                    # B = 0 at init
    with torch.no_grad():
        lin.lora_B.normal_()
    y = lin(x)
    lin.merge()
    assert torch.allclose(lin(x), y, atol=1e-5)
    assert sum(p.numel() for p in lin.parameters() if p.requires_grad) == 4 * (16 + 8)


def test_param_formula_qwen():
    assert lora_param_formula(QWEN25_05B, 16, ALL_LINEAR) == 8_798_208
    assert lora_param_formula(QWEN25_05B, 8, ["q_proj", "v_proj"]) == 540_672


def test_training_memory_orders():
    spec = EXAMPLES["Qwen2.5-7B"]
    full = training_memory(spec, "full-amp-adamw")
    lora, qlora = training_memory(spec, "lora"), training_memory(spec, "qlora")
    assert full["weights_gib"] + full["grads_gib"] + full["optimizer_gib"] == pytest.approx(16 * spec.params / 2**30)
    assert full["total_gib"] > lora["total_gib"] > qlora["total_gib"]
    assert training_memory(spec, "lora", grad_ckpt=False)["activations_gib"] > lora["activations_gib"]
