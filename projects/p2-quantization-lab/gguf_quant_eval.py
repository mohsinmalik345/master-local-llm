"""Project 2, llama.cpp side: create GGUF quantizations from the F16 GGUF with llama-quantize (optionally with an
importance matrix), then measure file size / bits per weight, VRAM buffers, perplexity + KL divergence vs F16
(llama-perplexity), speed (llama-bench) and greedy outputs (llama-completion). Appends to quant_lab.jsonl.

Steps (choose with --steps; default all):
  quantize   llama-quantize F16 -> each --types (and imatrix variants into the same folder)
  eval       llama-perplexity (F16 first: saves the base logits for KL), llama-bench, llama-completion

Run (from the course root; quantize is CPU-only, eval uses the GPU):
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python projects/p2-quantization-lab/gguf_quant_eval.py --steps quantize
  python tools/gpu_lock_run.py ~/llm-lab/venv/Scripts/python projects/p2-quantization-lab/gguf_quant_eval.py --steps eval \
      --types F16 Q8_0 Q6_K Q5_K_M Q4_K_M
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_config as C  # noqa: E402
import quantlib as ql  # noqa: E402
from llmlab.measure import save_result  # noqa: E402
from llmlab.paths import gguf_dir, lab_home, llama_cpp_bin  # noqa: E402

BASE = "qwen2.5-0.5b-instruct"
TYPES = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_K_S", "Q4_0", "Q3_K_M", "Q2_K"]
IMATRIX_TYPES = ["Q4_K_M", "IQ4_XS", "Q3_K_M", "Q2_K"]   # re-made with an importance matrix -> "<type>-imat"


def out_dir() -> Path:
    d = gguf_dir() / "quant_lab"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path_for(t: str) -> Path:
    if t == "F16":
        return gguf_dir() / f"{BASE}-fp16.gguf"
    return out_dir() / f"{BASE}-{t.lower()}.gguf"


def exe(name):
    p = llama_cpp_bin(name)
    if p is None:
        sys.exit(f"{name} not found: put llama.cpp binaries in ~/llm-lab/llama.cpp or set LLAMA_CPP_DIR")
    return str(p)


def run(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({r.returncode}):\n{r.stderr[-1500:]}")
    return r.stdout, r.stderr


def calib_text() -> Path:
    """~100 k characters of WikiText-2 far from the evaluation tokens (eval uses the first ~35 k characters)."""
    p = lab_home() / "data" / "calib_wikitext.txt"
    if not p.exists():
        p.write_text(ql.eval_text_path().read_text(encoding="utf-8")[700_000:800_000], encoding="utf-8")
    return p


def step_quantize(types, imatrix_types):
    f16 = path_for("F16")
    if not f16.exists():
        sys.exit(f"missing {f16}: download Qwen/Qwen2.5-0.5B-Instruct-GGUF qwen2.5-0.5b-instruct-fp16.gguf")
    q = exe("llama-quantize")
    for t in types:
        if t == "F16" or path_for(t).exists():
            continue
        t0 = time.time()
        _, err = run([q, str(f16), str(path_for(t)), t])
        print(f"quantized {t:8s} in {time.time() - t0:5.1f}s -> {path_for(t).stat().st_size / 2**20:7.1f} MiB")
    if imatrix_types:
        imat = out_dir() / "imatrix-wikitext.gguf"
        if not imat.exists():
            t0 = time.time()
            run([exe("llama-imatrix"), "-m", str(f16), "-f", str(calib_text()), "-o", str(imat), "-c", "512",
                 "--chunks", "40", "-ngl", "99"])
            print(f"imatrix computed on {calib_text().name} (40 x 512 tokens) in {time.time() - t0:.1f}s")
        for t in imatrix_types:
            dst = path_for(f"{t}-imat")
            if dst.exists():
                continue
            t0 = time.time()
            run([q, "--imatrix", str(imat), str(f16), str(dst), t])
            print(f"quantized {t + '-imat':12s} in {time.time() - t0:5.1f}s -> {dst.stat().st_size / 2**20:7.1f} MiB")


def parse_buffers(log: str) -> dict:
    """VRAM/RAM buffers llama.cpp reports while loading, e.g. 'CUDA0 model buffer size = 942.43 MiB'."""
    out = {}
    for dev, kind, mib in re.findall(r"(\w+) (model|KV|compute) buffer size\s*=\s*([\d.]+) MiB", log):
        out[f"{dev}_{kind}_mib"] = out.get(f"{dev}_{kind}_mib", 0) + float(mib)
    return out


def perplexity(path: Path, ngl: int, base_logits: Path, is_base: bool) -> dict:
    cmd = [exe("llama-perplexity"), "-m", str(path), "-c", str(C.WINDOW), "-ngl", str(ngl), "--chunks",
           str(C.LLAMA_CHUNKS), "--kl-divergence-base", str(base_logits)]
    cmd += ["-f", str(ql.eval_text_path())] if is_base else ["--kl-divergence"]
    out, err = run(cmd)
    log = out + err
    res = parse_buffers(log)
    m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", log)
    if m:
        res.update(ppl=float(m.group(1)), ppl_err=float(m.group(2)))
    for key, pat in (("ppl", r"Mean PPL\(Q\)\s*:\s*([\d.]+)"), ("ppl_base", r"Mean PPL\(base\)\s*:\s*([\d.]+)"),
                     ("kl_div", r"Mean\s+KLD:\s*([-\d.]+)"), ("kl_div_p99", r"99\.0%\s+KLD:\s*([-\d.]+)"),
                     ("top1_agree_pct", r"Same top p:\s*([\d.]+)")):
        m = re.search(pat, log)
        if m:
            res[key] = float(m.group(1))
    if "top1_agree_pct" in res:
        res["top1_agree"] = res.pop("top1_agree_pct") / 100
    if "ppl" not in res:
        raise RuntimeError("could not parse llama-perplexity output:\n" + log[-1500:])
    return res


def bench(path: Path, ngl: int) -> dict:
    out, _ = run([exe("llama-bench"), "-m", str(path), "-p", str(C.SPEED_PROMPT_TOKENS), "-n",
                  str(C.SPEED_NEW_TOKENS), "-r", "3", "-ngl", str(ngl), "-o", "json"])
    res = {}
    for row in json.loads(out[out.index("["):]):
        key = "prefill_tok_s" if row["n_prompt"] > 0 else "decode_tok_s"
        res[key] = row["avg_ts"]
        res[key + "_std"] = row["stddev_ts"]
        res["build"] = f"b{row.get('build_number')} ({row.get('build_commit')})"
        res["backends"] = row.get("backends")
    return res


def complete(path: Path, ngl: int) -> list[str]:
    outs = []
    for p in C.PROMPTS:
        out, _ = run([exe("llama-completion"), "-m", str(path), "-p", p, "-n", str(C.GEN_NEW_TOKENS), "--temp", "0",
                      "-ngl", str(ngl), "-no-cnv", "--no-display-prompt", "--simple-io", "--no-warmup", "-s", "0"])
        outs.append(out.strip())
    return outs


def step_eval(types, ngl, skip_text):
    base_logits = out_dir() / "f16-base-logits.kld"
    if not base_logits.exists() and "F16" not in types:
        types = ["F16"] + list(types)                       # KL needs the F16 logits first
    print(f"{'type':14s} {'MiB':>7s} {'bpw*':>6s} {'ppl':>8s} {'KL':>8s} {'top1':>6s} {'pp512 t/s':>9s}"
          f" {'tg128 t/s':>9s} {'GPU model MiB':>13s}")
    for t in types:
        path = path_for(t)
        if not path.exists():
            print(f"{t:14s} missing ({path.name}); run --steps quantize first")
            continue
        is_base = t == "F16"
        if is_base and base_logits.exists():
            base_logits.unlink()                            # regenerate so tokens and settings always match
        pp = perplexity(path, ngl, base_logits, is_base)
        sp = bench(path, ngl)
        outs = [] if skip_text else complete(path, ngl)
        size = path.stat().st_size
        res = {"variant": f"gguf-{t.lower()}", "file": path.name, "file_bytes": size,
               "bits_per_weight_true_params": 8 * size / 494_032_768, "weights_gib": size / 2**30, **pp, **sp,
               "outputs": outs}
        if is_base:
            res.update(kl_div=0.0, top1_agree=1.0, ppl_base=pp["ppl"])
        cfg = {"runtime": "llama.cpp", "runtime_version": sp.get("build"), "variant": f"gguf-{t.lower()}",
               "model": "Qwen/Qwen2.5-0.5B-Instruct (F16 GGUF from Qwen/Qwen2.5-0.5B-Instruct-GGUF)",
               "quant_type": t, "eval": f"wikitext-2-raw-v1 test, {C.LLAMA_CHUNKS} chunks x {C.WINDOW} "
               "(llama-perplexity scores the 2nd half of each chunk)", "batch": 1, "kv_dtype": "f16",
               "n_gpu_layers": ngl, "speed": f"llama-bench pp{C.SPEED_PROMPT_TOKENS} tg{C.SPEED_NEW_TOKENS} r3",
               "gen": f"llama-completion greedy (--temp 0), {C.GEN_NEW_TOKENS} new tokens"}
        save_result(C.RESULT_NAME, res, cfg)
        gpu = pp.get("CUDA0_model_mib", float("nan"))
        print(f"{t:14s} {size / 2**20:7.1f} {res['bits_per_weight_true_params']:6.2f} {pp['ppl']:8.3f}"
              f" {res.get('kl_div', float('nan')):8.4f} {res.get('top1_agree', float('nan')):6.3f}"
              f" {sp.get('prefill_tok_s', 0):9.0f} {sp.get('decode_tok_s', 0):9.1f} {gpu:13.1f}")
        if outs and not is_base:
            print(f"{'':14s} out[2]: {outs[2][:60]!r}")
    print("* bpw = file bits / 494.0 M true parameters (the GGUF stores the tied embedding twice, see lesson 5.5)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["quantize", "eval"], choices=["quantize", "eval"])
    ap.add_argument("--types", nargs="+", default=None,
                    help="types to quantize/evaluate; '-imat' suffix = importance-matrix variant")
    ap.add_argument("--no-imatrix", action="store_true")
    ap.add_argument("--ngl", type=int, default=99, help="layers on GPU (0 = CPU only)")
    ap.add_argument("--skip-text", action="store_true", help="skip the llama-completion outputs")
    args = ap.parse_args()
    if "quantize" in args.steps:
        plain = [t for t in (args.types or TYPES) if not t.endswith("-imat")]
        imat = [] if args.no_imatrix else ([t[:-5] for t in args.types if t.endswith("-imat")] if args.types
                                           else IMATRIX_TYPES)
        step_quantize(plain, imat)
    if "eval" in args.steps:
        step_eval(args.types or TYPES + [t + "-imat" for t in IMATRIX_TYPES], args.ngl, args.skip_text)


if __name__ == "__main__":
    main()
