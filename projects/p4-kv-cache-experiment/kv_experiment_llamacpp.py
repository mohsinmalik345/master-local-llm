"""P4 / Lesson 7.5 -- KV-cache experiments in llama.cpp (build b12952 verified). Results are appended to
~/llm-lab/results/kv_cache_experiment.jsonl.

Parts:
  memory    KV + compute buffer sizes for -ctk/-ctv in {f16, q8_0, q4_0} x context 1K..32K (llama-completion -lv 4)
  speed     decode tokens/s at increasing KV depth (llama-bench -d), per KV type
  ppl       perplexity of wikitext-2 with each KV type (llama-perplexity -ctk/-ctv)
  parallel  aggregate throughput vs number of parallel sequences (llama-batched-bench -npl)

    python tools/gpu_lock_run.py python projects/p4-kv-cache-experiment/kv_experiment_llamacpp.py --part memory
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from llmlab import vram
from llmlab.measure import save_result
from llmlab.paths import lab_home, llama_cpp_bin

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "06-vram-calculation" / "code"))
from calibrate_llamacpp import gguf_path, run_llama  # noqa: E402  (shared log parser, Lesson 6.3)

NAME = "kv_cache_experiment"
KV_TYPES = ["f16", "q8_0", "q4_0"]
KVMAP = {"f16": "fp16", "q8_0": "q8_0", "q4_0": "q4_0"}
SPEC = vram.EXAMPLES["Qwen2.5-0.5B"]


def exe(name: str) -> str:
    p = llama_cpp_bin(name)
    if p is None:
        raise SystemExit(f"{name} not found: put llama.cpp binaries in ~/llm-lab/llama.cpp or set LLAMA_CPP_DIR")
    return str(p)


def sh(cmd: list[str], timeout: int = 280) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{Path(cmd[0]).name} failed ({p.returncode}): {(p.stdout + p.stderr)[-500:]}")
    return p.stdout + "\n" + p.stderr


def base_cfg(a, **kw) -> dict:
    return {"framework": "llama.cpp", "build": "b12952", "model": gguf_path(a.gguf).name, "flash_attn": "on", **kw}


def part_memory(a):
    print(f"{'ctx':>6} | " + " | ".join(f"{t:>6} KV  pred" for t in KV_TYPES) + " | compute MiB (f16)")
    for ctx in a.contexts:
        cells = []
        compute = None
        for t in KV_TYPES:
            r = run_llama(gguf_path(a.gguf), ctx, t, t, n_predict=1)
            if r["returncode"] != 0:
                cells.append(f"{'FAIL':>16}")
                continue
            kv = r["kv"].get("CUDA0", 0.0)
            pred = vram.kv_cache_bytes(SPEC, ctx, KVMAP[t]) / 2**20
            compute = compute or r["compute"].get("CUDA0")
            cells.append(f"{kv:7.1f} {pred:7.1f}")
            save_result(NAME, {"part": "memory", "kv_mib": kv, "kv_pred_mib": pred, "compute_mib": r["compute"],
                               "model_mib": r["model"], "breakdown": r.get("breakdown")},
                        base_cfg(a, context=ctx, ctk=t, ctv=t, batch=1))
        print(f"{ctx:>6} | " + " | ".join(cells) + f" | {compute}")


def part_speed(a):
    depths = ",".join(str(d) for d in a.depths)
    print(f"decode tokens/s (tg{a.tg}) after a KV depth of N tokens; -fa on")
    for t in KV_TYPES:
        out = sh([exe("llama-bench"), "-m", str(gguf_path(a.gguf)), "-p", "0", "-n", str(a.tg), "-d", depths,
                  "-ctk", t, "-ctv", t, "-fa", "1", "-ngl", "99", "-r", str(a.reps), "-o", "json"], timeout=600)
        rows = json.loads(out[out.index("["): out.rindex("]") + 1])
        line = []
        for row in rows:
            line.append(f"d{row['n_depth']}: {row['avg_ts']:.0f}")
            save_result(NAME, {"part": "speed", "decode_tok_s": row["avg_ts"], "stddev": row.get("stddev_ts")},
                        base_cfg(a, context=row["n_depth"] + a.tg, depth=row["n_depth"], tg=a.tg, ctk=t, ctv=t,
                                 batch=1, reps=a.reps))
        print(f"  {t:5s} " + "  ".join(line))


def part_ppl(a):
    text = lab_home() / "data" / "wikitext-2-raw-test.txt"
    if not text.exists():
        raise SystemExit(f"missing {text}")
    print(f"llama-perplexity on wikitext-2 test, -c {a.ppl_ctx}, {a.chunks} chunks, model {gguf_path(a.gguf).name}")
    for kt, vt in [("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0")]:
        out = sh([exe("llama-perplexity"), "-m", str(gguf_path(a.gguf)), "-f", str(text), "-c", str(a.ppl_ctx),
                  "--chunks", str(a.chunks), "-ctk", kt, "-ctv", vt, "-fa", "on", "-ngl", "99"], timeout=600)
        m = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", out)
        ppl, err = (float(m.group(1)), float(m.group(2))) if m else (None, None)
        print(f"  K {kt:5s} V {vt:5s}  PPL = {ppl} +/- {err}")
        save_result(NAME, {"part": "ppl", "ppl": ppl, "ppl_err": err},
                    base_cfg(a, context=a.ppl_ctx, chunks=a.chunks, ctk=kt, ctv=vt, batch=1,
                             dataset="wikitext-2-raw test"))


def part_parallel(a):
    npl = ",".join(str(n) for n in a.npl)
    ctx = (a.npp + a.ntg) * max(a.npl)
    print(f"llama-batched-bench: prompt {a.npp}, generate {a.ntg}, parallel sequences {npl}, -c {ctx}")
    for t in ["f16", "q8_0"]:
        out = sh([exe("llama-batched-bench"), "-m", str(gguf_path(a.gguf)), "-c", str(ctx), "-b", "2048", "-ub", "512",
                  "-npp", str(a.npp), "-ntg", str(a.ntg), "-npl", npl, "-ctk", t, "-ctv", t, "-fa", "on", "-ngl", "99",
                  "--output-format", "jsonl"], timeout=600)
        for line in out.splitlines():
            if line.startswith("{") and '"pp"' in line:
                r = json.loads(line)
                print(f"  KV {t:5s} B={r['pl']:>3}  prefill {r['speed_pp']:8.0f} tok/s   decode {r['speed_tg']:7.1f} tok/s "
                      f"aggregate ({r['speed_tg'] / r['pl']:6.1f} per sequence)")
                save_result(NAME, {"part": "parallel", **r}, base_cfg(a, ctk=t, ctv=t, context=ctx, batch=r["pl"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["memory", "speed", "ppl", "parallel"])
    ap.add_argument("--gguf", default="fp16", help="fp16 | q8_0 | q4_k_m | path.gguf (fp16 isolates the KV effect)")
    ap.add_argument("--contexts", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384, 32768])
    ap.add_argument("--depths", type=int, nargs="+", default=[0, 1024, 4096, 8192, 16384, 32000])
    ap.add_argument("--tg", type=int, default=64)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--ppl-ctx", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=20)
    ap.add_argument("--npl", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--npp", type=int, default=512)
    ap.add_argument("--ntg", type=int, default=64)
    a = ap.parse_args()
    {"memory": part_memory, "speed": part_speed, "ppl": part_ppl, "parallel": part_parallel}[a.part](a)


if __name__ == "__main__":
    main()
