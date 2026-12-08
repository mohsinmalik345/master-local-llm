"""Lesson 3.4: decode and prefill speed limits, computed and (optionally) measured.

Decode bound  (memory):  tok/s <= bandwidth / bytes read per token        (weights + KV cache)
Prefill bound (compute): tok/s <= FLOPS / (2 * params)                     (2 FLOPs per weight per token)

Without --measure this is a pure calculator (CPU only, instant). With --measure it loads the lab model on the
GPU, measures decode tok/s at several batch sizes and prefill tok/s, and compares them with the bounds.
With --ollama it also asks the local Ollama server for its decode speed on the same model family.

Run:  python modules/03-gpu-architecture/code/decode_roofline.py
      python tools/gpu_lock_run.py python modules/03-gpu-architecture/code/decode_roofline.py --measure --ollama
"""
import argparse
import sys

from llmlab import DEFAULT_MODEL, vram

# Datasheet numbers (sources in lesson 3.4). bw = GB/s, tf = dense FP16/BF16 tensor TFLOPS with FP32 accumulate.
GPUS = {
    "RTX 1000 Ada Laptop (6 GB)": dict(bw=192, tf=None, vram=6),  # NVIDIA does not publish dense TFLOPS
    "RTX 4060 Ti 16GB": dict(bw=288, tf=None, vram=16),
    "RTX 4080 16GB": dict(bw=716.8, tf=97.5, vram=16),
    "RTX 3090 Ti 24GB": dict(bw=1008, tf=80, vram=24),
    "RTX 4090 24GB": dict(bw=1008, tf=165.2, vram=24),
    "RTX 5090 32GB": dict(bw=1792, tf=None, vram=32),
    "Apple M4 Max (546 GB/s)": dict(bw=546, tf=None, vram=128),
    "H100 SXM 80GB": dict(bw=3350, tf=989, vram=80),
}


def calculator(context):
    print(f"Decode upper bound, batch 1, context {context} tokens, fp16 KV cache (tok/s = bandwidth / bytes per token)\n")
    models = [("Qwen2.5-0.5B", "bf16"), ("Llama-3.1-8B", "bf16"), ("Llama-3.1-8B", "q4_k_m"),
              ("Qwen2.5-32B", "q4_k_m"), ("Llama-3.1-70B", "q4_k_m")]
    hdr = f"{'GPU':28s}" + "".join(f"{m + ' ' + f:>22s}" for m, f in models)
    print(hdr)
    for g, s in GPUS.items():
        row = f"{g:28s}"
        for m, f in models:
            spec = vram.EXAMPLES[m]
            need = vram.estimate(spec, f, context=context).total_gib
            ub = vram.decode_tok_s_upper_bound(spec, f, context, s["bw"])
            row += f"{ub:15.0f}{'' if need <= s['vram'] else ' (OOM)':>7s}"
        print(row)
    print("\n(OOM) = estimated total VRAM (llmlab.vram.estimate) exceeds the card's memory; the bound then does not apply.")
    print("\nPrefill compute bound, tok/s = FLOPS / (2 * params), at 100% of datasheet dense TFLOPS:")
    for g, s in GPUS.items():
        if s["tf"]:
            print(f"  {g:28s} 8B model: {s['tf'] * 1e12 / (2 * 8.03e9):8.0f} tok/s   "
                  f"0.5B model: {s['tf'] * 1e12 / (2 * 0.494e9):9.0f} tok/s")


def measure(model_name, bandwidth_gbs, tflops):
    import torch
    from transformers import AutoModelForCausalLM

    from llmlab.measure import save_result, time_generate, timer
    if not torch.cuda.is_available():
        sys.exit("--measure needs a CUDA GPU (or edit the device for MPS).")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda").eval()
    spec = vram.EXAMPLES["Qwen2.5-0.5B"] if "0.5B" in model_name else vram.from_hf_config(model.config.to_dict())
    params = sum(p.numel() for p in model.parameters())
    wbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"\nModel {model_name}: {params / 1e6:.0f} M params, {wbytes / 2**30:.2f} GiB of bf16 weights")
    print(f"Decode bound at measured {bandwidth_gbs:.0f} GB/s: {bandwidth_gbs * 1e9 / wbytes:.0f} tok/s (batch 1)\n")

    prompt = torch.randint(100, 20000, (1, 32), device="cuda")
    time_generate(model, prompt, max_new_tokens=8, do_sample=False)  # warm-up
    print(f"{'batch':>5} {'per-seq tok/s':>14} {'aggregate tok/s':>16} {'weight GB/s implied':>20}")
    rows = {}
    for b in (1, 4, 16, 64):
        r = time_generate(model, prompt.repeat(b, 1), max_new_tokens=64, min_new_tokens=64, do_sample=False)
        agg = r["decode_tok_s"] * b
        rows[f"decode_b{b}"] = agg
        print(f"{b:5d} {r['decode_tok_s']:14.1f} {agg:16.1f} {r['decode_tok_s'] * wbytes / 1e9:20.1f}")

    for n in (512, 2048):
        ids = torch.randint(100, 20000, (1, n), device="cuda")
        with torch.no_grad():
            model(ids)
            with timer() as t:
                model(ids)
        tps = n / t["s"]
        rows[f"prefill_{n}"] = tps
        print(f"prefill {n:5d} tokens: {t['s'] * 1e3:7.1f} ms -> {tps:8.0f} tok/s   "
              f"achieved {2 * params * tps / 1e12:5.2f} TFLOPS (bound at {tflops} TFLOPS: "
              f"{tflops * 1e12 / (2 * params):.0f} tok/s)")
    save_result("m03_decode_roofline", rows, {"model": model_name, "dtype": "bf16", "framework": "transformers",
                                              "attn": "default", "gen": "greedy, 64 new tokens, prompt 32"})


def ollama(model_tag):
    try:
        import httpx
    except ImportError:
        sys.exit("pip install httpx")
    try:
        body = {"model": model_tag, "prompt": "Write a long story about a lighthouse keeper.", "stream": False,
                "options": {"num_predict": 128, "temperature": 0}}
        httpx.post("http://localhost:11434/api/generate", json=body | {"options": {"num_predict": 4}}, timeout=120)
        r = httpx.post("http://localhost:11434/api/generate", json=body, timeout=300).json()
    except httpx.HTTPError as e:
        print(f"Ollama not reachable at localhost:11434 ({e}); skipping.")
        return
    tps = r["eval_count"] / (r["eval_duration"] / 1e9)
    print(f"\nOllama {model_tag}: decode {tps:.1f} tok/s over {r['eval_count']} tokens "
          f"(prompt eval {r['prompt_eval_count'] / (r['prompt_eval_duration'] / 1e9):.0f} tok/s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--measure", action="store_true", help="load the model on the GPU and measure")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--bandwidth-gbs", type=float, default=165.0, help="measured read bandwidth (bandwidth_bench.py)")
    ap.add_argument("--tflops", type=float, default=18.0, help="measured bf16 TFLOPS (matmul_tflops.py)")
    ap.add_argument("--ollama", default=None, nargs="?", const="qwen2.5:0.5b", help="also query Ollama (tag)")
    args = ap.parse_args()
    calculator(args.context)
    if args.measure:
        measure(args.model, args.bandwidth_gbs, args.tflops)
    if args.ollama:
        ollama(args.ollama)


if __name__ == "__main__":
    main()
