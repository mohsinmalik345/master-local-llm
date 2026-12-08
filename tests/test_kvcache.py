"""Fast CPU tests for Module 7 / Project 4 code: the from-scratch KV cache, the toy paged allocator and the
llama.cpp log parser. No downloads, no model loads."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules" / "07-kv-cache" / "code"))
sys.path.insert(0, str(ROOT / "modules" / "06-vram-calculation" / "code"))
import calibrate_llamacpp as cl  # noqa: E402
import paged_kv as pk  # noqa: E402


def test_scratch_decoder_cache_matches_recompute():
    torch = pytest.importorskip("torch")
    import kv_from_scratch as kfs
    cfg = kfs.TinyConfig(vocab=256, hidden=64, layers=2, heads=4, kv_heads=2, ffn=128)
    p = kfs.init_params(cfg, seed=1)
    prompt = torch.randint(0, cfg.vocab, (2, 7), generator=torch.Generator().manual_seed(1))
    ids_a, log_a = kfs.generate_no_cache(p, cfg, prompt, 6)
    ids_b, log_b, cache = kfs.generate_with_cache(p, cfg, prompt, 6)
    assert torch.equal(ids_a, ids_b)
    assert torch.allclose(log_a, log_b, atol=1e-4)
    # cache holds prompt + 5 decoded tokens (the last sampled token is never fed back)
    assert cache[0][0].shape == (2, cfg.kv_heads, 7 + 5, cfg.head_dim)
    assert kfs.cache_bytes(cache) == 2 * cfg.layers * 2 * 12 * cfg.kv_heads * cfg.head_dim * 4
    assert kfs.matmul_flops(cfg, 7, 6, cached=False) > kfs.matmul_flops(cfg, 7, 6, cached=True)


def test_paged_block_table_and_release():
    c = pk.PagedKVCache(num_blocks=4, block_size=4)
    c.add_sequence("a", list(range(9)))                  # 9 tokens -> 3 blocks
    assert c.seqs["a"].block_table == [0, 1, 2] and c.slot("a", 8) == (2, 0)
    with pytest.raises(pk.OutOfBlocks):
        c.add_sequence("b", list(range(8)))              # needs 2 blocks, only 1 free
    assert "b" not in c.seqs and c.used_blocks == 3       # failed request released its partial allocation
    c.free_sequence("a")
    assert c.used_blocks == 0


def test_fork_copy_on_write():
    c = pk.PagedKVCache(num_blocks=8, block_size=4)
    c.add_sequence("p", list(range(6)))
    c.fork("p", "c")
    assert c.ref[0] == 2 and c.ref[1] == 2
    c.append_token("c", 42)                               # partial shared block -> copied
    assert c.copies == 1 and c.seqs["c"].block_table[0] == c.seqs["p"].block_table[0]
    assert c.seqs["c"].block_table[1] != c.seqs["p"].block_table[1]
    c.append_token("p", 7)                                # parent's block is no longer shared -> no copy
    assert c.copies == 1


def test_prefix_caching_hits_and_eviction():
    c = pk.PagedKVCache(num_blocks=6, block_size=4, prefix_caching=True)
    sys_prompt = list(range(100, 108))                    # 2 full blocks
    assert c.add_sequence("u0", sys_prompt + [1]) == 0
    assert c.add_sequence("u1", sys_prompt + [2]) == 8
    assert c.used_blocks == 4                             # 2 shared + 1 private each
    c.free_sequence("u0"), c.free_sequence("u1")
    assert c.used_blocks == 0 and len(c.evictable) == 2   # cached blocks stay resident but evictable
    c.add_sequence("big", list(range(24)))                # needs all 6 blocks -> evicts the cached ones
    assert len(c.evictable) == 0 and c.used_blocks == 6


def test_capacity_simulation_paged_beats_contiguous():
    r = pk.simulate(capacity_tokens=16384, max_len=2048, block_size=16, n_requests=50)
    assert r["paged_concurrent"] > r["contiguous_concurrent"]
    assert r["paged_utilisation"] > 0.95


LOG = """
0.00.698.111 I load_tensors:   CPU_Mapped model buffer size =   259.66 MiB
0.00.698.112 I load_tensors:        CUDA0 model buffer size =   942.43 MiB
0.01.239.474 I llama_context:  CUDA_Host  output buffer size =     0.58 MiB
0.01.243.166 I llama_kv_cache:      CUDA0 KV buffer size =    48.00 MiB
0.01.243.177 I llama_kv_cache: size =   48.00 MiB (  4096 cells,  24 layers,  1/1 seqs), K (f16):   24.00 MiB, V (f16):   24.00 MiB
0.01.254.674 I sched_reserve:      CUDA0 compute buffer size =   307.77 MiB
0.01.254.682 I sched_reserve:  CUDA_Host compute buffer size =    11.02 MiB
0.01.397.455 I common_perf_print: prompt eval time =      20.00 ms /    10 tokens (    2.00 ms per token,   500.00 tokens per second)
0.01.397.457 I common_perf_print:        eval time =      72.15 ms /     8 runs   (    9.02 ms per token,   110.87 tokens per second)
0.01.397.588 I common_memory_breakdown_print: |   - CUDA0 (RTX 1000 Ada Generation Laptop GPU) |  6140 = 3771 + (1298 =   942 +      48 +     307) +        1071 |
"""


def test_parse_llama_log():
    r = cl.parse_llama_log(LOG)
    assert r["model"] == {"CPU_Mapped": 259.66, "CUDA0": 942.43}
    assert r["kv"]["CUDA0"] == 48.0 and r["compute"]["CUDA_Host"] == 11.02
    assert r["kv_summary"]["cells"] == 4096 and r["kv_summary"]["k_type"] == "f16"
    assert r["breakdown"]["unaccounted"] == 1071 and r["breakdown"]["self"] == 1298
    assert r["eval_tok_s"] == 110.87 and r["prompt_tok_s"] == 500.0
