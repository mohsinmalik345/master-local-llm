"""Quantization evaluation framework (Lesson 12.4): identical prompts and data for every precision / runtime.

Configurations (one per invocation, so load time and memory are measured in a fresh process):
  hf:bf16  hf:fp16  hf:int8  hf:nf4                 Transformers (+ bitsandbytes for int8 / nf4)
  gguf:<type>[:kv=<type>]                            llama.cpp llama-server, e.g. gguf:q4_k_m, gguf:q4_k_m:kv=q8_0

For each configuration it records
  quality   MMLU accuracy on a fixed-seed subset (generative letter answer, greedy; identical chat prompt everywhere)
            + Wilson 95% CI; per-item answers are saved so the report can compute flips and McNemar tests
  ppl       WikiText-2 test perplexity, llama.cpp convention (ctx 512, score 2nd half of each chunk) -- the HF
            path uses the same convention (evalkit.chunked_second_half_nll), so numbers are comparable
  kl        mean KL(baseline || config) of next-token distributions on the same text
            (HF configs vs HF bf16; GGUF configs vs GGUF f16 via llama-perplexity --kl-divergence)
  speed     TTFT, decode tok/s and total time for a fixed ~400-token prompt + 128 forced new tokens (median of 3)
  memory    device-level VRAM in use (nvidia-smi, minus the idle baseline) and, for HF, the PyTorch peak
  load_s    time from start to a model ready to serve
Then  --report  prints the comparison table, flip rates and McNemar p-values vs the baseline.

Run each config through the lock, e.g.
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python modules/12-evaluation/code/eval_framework.py --config hf:bf16
  python modules/12-evaluation/code/eval_framework.py --prepare-gguf q6_k q5_k_m q3_k_m q2_k   (llama-quantize, CPU)
  python modules/12-evaluation/code/eval_framework.py --report
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import statistics
import subprocess
import time
from pathlib import Path

from llmlab import DEFAULT_MODEL
from llmlab.measure import load_results, save_result
from llmlab.paths import gguf_dir, lab_home, llama_cpp_bin, results_dir
from evalkit import (chunked_second_half_nll, extract_choice, mcnemar_exact, mmlu_prompt, mmlu_subset,
                     wikitext2_test, wilson_ci)

NAME = "eval_framework"
ITEMS_DIR = results_dir() / "eval_framework_items"
GGUF_PREFIX = "qwen2.5-0.5b-instruct"
MC_SUFFIX = "\nReply with only the letter of the correct answer."
SPEED_NEW = 128


def gpu_used_gib() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def speed_prompt(tok) -> str:
    ids = tok(wikitext2_test()[:6000], add_special_tokens=False)["input_ids"][:400]
    return tok.decode(ids)


def wikitext_file() -> Path:
    p = lab_home() / "data" / "wikitext-2-raw-test.txt"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(wikitext2_test(), encoding="utf-8")
    return p

# ---------------------------------------------------------------------------------------------- HF backend

def run_hf(quant: str, args, rows, tok) -> tuple[dict, dict, list]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from llmlab.measure import time_generate
    if not torch.cuda.is_available():
        raise SystemExit("HF configs need a CUDA GPU for meaningful speed/memory numbers")
    kw = {"device_map": {"": 0}, "use_kernels": False, "revision": args.revision}
    kw["dtype"] = torch.float16 if quant == "fp16" else torch.bfloat16
    if quant == "int8":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    base_gpu = gpu_used_gib()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
    torch.cuda.synchronize(); load_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()

    # quality: generative MMLU, batched, left padding
    tok.padding_side = "left"
    preds = []
    t0 = time.perf_counter()
    for i in range(0, len(rows), 16):
        prompts = [tok.apply_chat_template([{"role": "user", "content": mmlu_prompt(r) + MC_SUFFIX}], tokenize=False,
                                           add_generation_prompt=True) for r in rows[i:i + 16]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
        preds += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    mmlu_s = time.perf_counter() - t0

    # perplexity, llama.cpp convention
    ids = tok(wikitext2_test(), add_special_tokens=False)["input_ids"]
    nll, n = chunked_second_half_nll(model, ids, 512, args.ppl_chunks)

    # speed: fixed prompt, forced 128 new tokens
    p_ids = tok(speed_prompt(tok), return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    time_generate(model, p_ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)  # warm-up
    runs = [time_generate(model, p_ids, max_new_tokens=SPEED_NEW, min_new_tokens=SPEED_NEW, do_sample=False,
                          pad_token_id=tok.pad_token_id) for _ in range(3)]
    peak = torch.cuda.max_memory_allocated() / 2**30
    used = gpu_used_gib()

    # KL vs the bf16 reference on the first --kl-chunks chunks (both models in memory: <= 2.5 GiB for 0.5B)
    kl = agree = None
    if quant != "bf16":
        ref = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map={"": 0},
                                                   use_kernels=False).eval()
        kls, agrees = [], []
        with torch.no_grad():
            for c in range(args.kl_chunks):
                x = torch.tensor([ids[c * 512:(c + 1) * 512]], device="cuda")
                lp_r = torch.log_softmax(ref(input_ids=x).logits[0, 256:-1].float(), -1)
                lp_q = torch.log_softmax(model(input_ids=x).logits[0, 256:-1].float(), -1)
                kls.append((lp_r.exp() * (lp_r - lp_q)).sum(-1))
                agrees.append(lp_r.argmax(-1) == lp_q.argmax(-1))
        kl = torch.cat(kls).mean().item(); agree = torch.cat(agrees).float().mean().item()
        del ref

    res = {"ppl": math.exp(nll / n), "ppl_tokens": n, "kl": kl, "top1_agree": agree,
           "vram_gib": None if used is None or base_gpu is None else used - base_gpu, "peak_alloc_gib": peak,
           "weights_gib": model.get_memory_footprint() / 2**30, "load_s": load_s, "mmlu_time_s": mmlu_s,
           "ttft_s": statistics.median(r["ttft_s"] for r in runs),
           "decode_tok_s": statistics.median(r["decode_tok_s"] for r in runs),
           "total_gen_s": statistics.median(r["total_s"] for r in runs), "speed_prompt_tokens": p_ids.shape[1]}
    cfg = {"runtime": "transformers", "framework": f"transformers {transformers.__version__}, torch {torch.__version__}",
           "precision": quant, "quant": quant, "kv_cache_type": "bf16" if quant != "fp16" else "fp16",
           "attn": "sdpa", "context": 512}
    return res, cfg, preds

# -------------------------------------------------------------------------------------------- GGUF backend

@contextlib.contextmanager
def llama_server(model: Path, kv: str | None, ctx: int, port: int):
    import httpx
    exe = llama_cpp_bin("llama-server")
    if exe is None:
        raise SystemExit("llama-server not found (set LLAMA_CPP_DIR or unpack llama.cpp into ~/llm-lab/llama.cpp)")
    cmd = [str(exe), "-m", str(model), "-ngl", "99", "-c", str(ctx), "--port", str(port), "-np", "1", "--no-webui",
           "-fa", "on"]
    if kv:
        cmd += ["-ctk", kv, "-ctv", kv]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            if proc.poll() is not None:
                raise SystemExit(f"llama-server exited ({proc.returncode}); run this command by hand: {' '.join(cmd)}")
            with contextlib.suppress(httpx.HTTPError):
                if httpx.get(url + "/health", timeout=1).status_code == 200:
                    break
            time.sleep(0.25)
        else:
            raise SystemExit("llama-server not healthy after 60 s")
        yield url
    finally:
        proc.terminate(); proc.wait(timeout=30)


def stream_completion(url: str, prompt: str) -> dict:
    import httpx
    t0 = time.perf_counter()
    first, n, timings = None, 0, {}
    body = {"prompt": prompt, "n_predict": SPEED_NEW, "temperature": 0, "ignore_eos": True, "stream": True,
            "cache_prompt": False}
    with httpx.stream("POST", url + "/completion", json=body, timeout=120) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("content"):
                n += 1
                first = first or time.perf_counter()
            if ev.get("stop"):
                timings = ev.get("timings", {})
    total = time.perf_counter() - t0
    return {"ttft_s": (first or time.perf_counter()) - t0, "total_s": total,
            "decode_tok_s": timings.get("predicted_per_second"), "prompt_tokens": timings.get("prompt_n"),
            "new_tokens": timings.get("predicted_n", n)}


def llama_perplexity(model: Path, kv: str | None, chunks: int, extra: list[str]) -> str:
    exe = llama_cpp_bin("llama-perplexity")
    if exe is None:
        raise SystemExit("llama-perplexity not found")
    cmd = [str(exe), "-m", str(model), "-f", str(wikitext_file()), "-c", "512", "--chunks", str(chunks), "-ngl", "99",
           "-fa", "on", *extra]
    if kv:
        cmd += ["-ctk", kv, "-ctv", kv]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise SystemExit(f"llama-perplexity failed:\n{p.stderr[-2000:]}")
    return p.stdout + p.stderr


def run_gguf(qtype: str, kv: str | None, args, rows, tok) -> tuple[dict, dict, list]:
    import httpx
    model = gguf_dir() / f"{GGUF_PREFIX}-{qtype}.gguf"
    if not model.exists():
        raise SystemExit(f"{model} not found -- run --prepare-gguf {qtype} (or download it from Qwen/Qwen2.5-0.5B-Instruct-GGUF)")
    base_gpu = gpu_used_gib()
    t0 = time.perf_counter()
    with llama_server(model, kv, args.ctx, args.port) as url:
        load_s = time.perf_counter() - t0
        preds = []
        t0 = time.perf_counter()
        for r in rows:
            resp = httpx.post(url + "/v1/chat/completions", timeout=60, json={
                "messages": [{"role": "user", "content": mmlu_prompt(r) + MC_SUFFIX}], "temperature": 0,
                "max_tokens": 3, "seed": 0})
            resp.raise_for_status()
            preds.append(resp.json()["choices"][0]["message"]["content"])
        mmlu_s = time.perf_counter() - t0
        prompt = speed_prompt(tok)
        stream_completion(url, prompt[:200])  # warm-up
        runs = [stream_completion(url, prompt) for _ in range(3)]
        used = gpu_used_gib()
    log = llama_perplexity(model, kv, args.ppl_chunks, [])
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    ppl, ppl_err = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    kl = agree = None
    base_logits = lab_home() / "tmp" / f"kld_base_f16_c{args.kl_chunks}.bin"
    if qtype == "fp16" and kv is None:
        base_logits.parent.mkdir(parents=True, exist_ok=True)
        llama_perplexity(model, None, args.kl_chunks, ["--kl-divergence-base", str(base_logits)])
    elif base_logits.exists():
        log = llama_perplexity(model, kv, args.kl_chunks, ["--kl-divergence-base", str(base_logits), "--kl-divergence"])
        mk = re.search(r"Mean\s+KLD:\s+([-\d.]+)", log)
        ma = re.search(r"Same top p:\s+([\d.]+)", log)
        kl = float(mk.group(1)) if mk else None
        agree = float(ma.group(1)) / 100 if ma else None
    else:
        print(f"(no KL: run gguf:f16 first to create {base_logits})")
    res = {"ppl": ppl, "ppl_err": ppl_err, "kl": kl, "top1_agree": agree,
           "vram_gib": None if used is None or base_gpu is None else used - base_gpu,
           "weights_gib": model.stat().st_size / 2**30, "load_s": load_s, "mmlu_time_s": mmlu_s,
           "ttft_s": statistics.median(r["ttft_s"] for r in runs),
           "decode_tok_s": statistics.median(r["decode_tok_s"] for r in runs if r["decode_tok_s"]),
           "total_gen_s": statistics.median(r["total_s"] for r in runs), "speed_prompt_tokens": runs[0]["prompt_tokens"]}
    cfg = {"runtime": "llama.cpp", "framework": f"llama-server ({llama_cpp_bin('llama-server').parent.name})",
           "gguf": model.name, "precision": qtype, "quant": qtype + (f"+kv_{kv}" if kv else ""),
           "kv_cache_type": kv or "f16", "flash_attn": "on", "context": args.ctx}
    return res, cfg, preds

# ------------------------------------------------------------------------------------------------- report

def report(baseline: str):
    recs = {}
    for r in load_results(NAME):
        recs[r["config"]["label"]] = r  # latest record per label wins
    if not recs:
        raise SystemExit("no eval_framework results yet")
    items = {lbl: json.loads((ITEMS_DIR / f"{lbl.replace(':', '_')}.json").read_text())
             for lbl in recs if (ITEMS_DIR / f"{lbl.replace(':', '_')}.json").exists()}
    base = items.get(baseline)
    hdr = (f"{'config':<22}{'MMLU acc [95% CI]':>22}{'flips':>7}{'changed':>8}{'McNemar p':>10}{'PPL':>8}{'KL':>9}{'top1':>7}"
           f"{'VRAM':>7}{'load s':>7}{'TTFT ms':>8}{'tok/s':>7}{'gen s':>7}")
    print(f"baseline for flips/McNemar: {baseline}\n{hdr}\n{'-' * len(hdr)}")
    for lbl, r in recs.items():
        x = r["result"]
        it = items.get(lbl)
        flips = changed = p = "—"
        if base and it and lbl != baseline:
            mc = mcnemar_exact(base["correct"], it["correct"])
            flips = f"{mc['discordant'] / len(it['correct']):.1%}"   # correct<->incorrect changes
            changed = f"{sum(a != b for a, b in zip(base['pred'], it['pred'])) / len(it['pred']):.1%}"
            p = f"{mc['p_value']:.2f}"
        f = lambda v, fmt: "—" if v is None else format(v, fmt)  # noqa: E731
        acc = f"{x['accuracy']:.1%} [{x['accuracy_ci'][0]:.0%},{x['accuracy_ci'][1]:.0%}]"
        print(f"{lbl:<22}{acc:>22}{flips:>7}{changed:>8}{p:>10}{f(x.get('ppl'), '.3f'):>8}{f(x.get('kl'), '.4f'):>9}"
              f"{f(x.get('top1_agree'), '.3f'):>7}{f(x.get('vram_gib'), '.2f'):>7}{f(x.get('load_s'), '.1f'):>7}"
              f"{f(x.get('ttft_s') and x['ttft_s'] * 1e3, '.0f'):>8}{f(x.get('decode_tok_s'), '.0f'):>7}"
              f"{f(x.get('total_gen_s'), '.2f'):>7}")
    print("\nflips = share of items that changed correct<->incorrect vs the baseline (Dutta et al., 2024); changed = answer letter differs;"
          "\nKL: HF configs vs HF bf16, GGUF configs vs GGUF fp16; VRAM = nvidia-smi used minus idle baseline (GiB)")


def prepare_gguf(types: list[str]):
    q = llama_cpp_bin("llama-quantize")
    src = gguf_dir() / f"{GGUF_PREFIX}-fp16.gguf"
    if q is None or not src.exists():
        raise SystemExit("need llama-quantize and the fp16 GGUF in ~/llm-lab/models/gguf")
    for t in types:
        dst = gguf_dir() / f"{GGUF_PREFIX}-{t}.gguf"
        if dst.exists():
            print(f"exists: {dst.name}")
            continue
        subprocess.run([str(q), str(src), str(dst), t.upper()], check=True, capture_output=True)
        print(f"created {dst.name} ({dst.stat().st_size / 2**20:.0f} MiB) with llama-quantize, no imatrix")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="hf:bf16 | hf:fp16 | hf:int8 | hf:nf4 | gguf:<type>[:kv=<type>]")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default="7ae557604adf67be50417f59c2c2f167def9a775")
    ap.add_argument("--mmlu-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ppl-chunks", type=int, default=40)
    ap.add_argument("--kl-chunks", type=int, default=10)
    ap.add_argument("--ctx", type=int, default=4096, help="llama-server context size")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--baseline", default="hf:bf16")
    ap.add_argument("--prepare-gguf", nargs="+", metavar="TYPE")
    args = ap.parse_args()
    if args.prepare_gguf:
        return prepare_gguf(args.prepare_gguf)
    if args.report:
        return report(args.baseline)
    if not args.config:
        ap.error("give --config, --report or --prepare-gguf")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    rows = mmlu_subset(args.mmlu_n, args.seed)
    kind, _, rest = args.config.partition(":")
    if kind == "hf":
        res, cfg, preds = run_hf(rest, args, rows, tok)
    elif kind == "gguf":
        qtype, _, kvpart = rest.partition(":")
        res, cfg, preds = run_gguf(qtype, kvpart.removeprefix("kv=") or None, args, rows, tok)
    else:
        ap.error(f"unknown config {args.config}")
    letters = [extract_choice(p) for p in preds]
    correct = [l == "ABCD"[r["answer"]] for l, r in zip(letters, rows)]
    k = sum(correct)
    res.update(accuracy=k / len(rows), accuracy_ci=wilson_ci(k, len(rows)), mmlu_unparsed=letters.count(None))
    ITEMS_DIR.mkdir(parents=True, exist_ok=True)
    (ITEMS_DIR / f"{args.config.replace(':', '_')}.json").write_text(json.dumps({"pred": letters, "correct": correct}))
    cfg.update(label=args.config, model=args.model, revision=args.revision, dataset="cais/mmlu test", mmlu_n=len(rows),
               mmlu_seed=args.seed, mmlu_method="generative letter, chat template, greedy, max 3 tokens",
               ppl_dataset="wikitext-2-raw-v1 test", ppl_ctx=512, ppl_chunks=args.ppl_chunks, batch=1,
               speed=f"~400-token prompt + {SPEED_NEW} forced tokens, greedy, median of 3")
    save_result(NAME, res, cfg)
    print(json.dumps({"config": args.config, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}}))


if __name__ == "__main__":
    main()
