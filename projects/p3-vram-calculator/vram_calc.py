"""P3 VRAM calculator: a command-line front end for llmlab.vram (all formulas live there; this file only parses
inputs, loads configs and formats output).

Examples
  # architecture from the Hugging Face Hub (only config.json is downloaded, a few KB)
  python vram_calc.py estimate --hf Qwen/Qwen2.5-7B-Instruct --weights q4_k_m --context 32768 --budget 8
  # a local config.json
  python vram_calc.py estimate --config path/to/config.json --weights nf4 --kv-dtype fp8 --budget 12
  # manual architecture (Llama-3.1-8B), 4 concurrent requests of 8K tokens
  python vram_calc.py estimate --params 8.03e9 --layers 32 --hidden 4096 --heads 32 --kv-heads 8 --vocab 128256 \
      --intermediate 14336 --weights q4_k_m --context 8192 --concurrent 4 --budget 16
  # a built-in reference architecture
  python vram_calc.py estimate --example "Llama-3.1-70B" --weights q4_k_m --budget 48
  # memory-budget table: quant x KV dtype x context, as Markdown or CSV
  python vram_calc.py compare --hf Qwen/Qwen2.5-14B-Instruct --budget 16 --weights q8_0 q4_k_m \
      --kv-dtypes fp16 q8_0 q4_0 --contexts 4096 16384 32768 --format md --out budget.md

All numbers are ESTIMATES (see Module 6): weights and KV cache are exact arithmetic for the chosen format; the
'additional' column (activations, fragmentation, runtime overhead) is a calibrated heuristic.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

from llmlab import vram

# Accept llama.cpp / vLLM spellings of KV dtypes as well as llmlab's names.
KV_ALIASES = {"f16": "fp16", "float16": "fp16", "half": "fp16", "bfloat16": "bf16", "f32": "fp32", "fp8_e4m3": "fp8",
              "fp8_e5m2": "fp8", "f8_e4m3": "fp8", "auto": "fp16"}
COLUMNS = ["weights", "kv_dtype", "context", "sequences", "weights_gib", "kv_gib", "additional_gib", "total_gib",
           "fits", "headroom_gib", "max_context"]


class ConfigError(Exception):
    pass


def kv_name(name: str) -> str:
    n = KV_ALIASES.get(name.lower(), name.lower())
    if n not in vram.KV_BYTES:
        raise argparse.ArgumentTypeError(f"unknown KV dtype {name!r}; choose from {sorted(vram.KV_BYTES)} "
                                         f"or {sorted(KV_ALIASES)}")
    return n


def weight_name(name: str) -> str:
    if name.lower() not in vram.WEIGHT_FORMATS:
        raise argparse.ArgumentTypeError(f"unknown weight format {name!r}; choose from {sorted(vram.WEIGHT_FORMATS)}")
    return name.lower()


def load_hf_config(repo_id: str, revision: str | None = None) -> dict:
    """Download only config.json. Gated/private/missing repos raise ConfigError with an actionable message."""
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (EntryNotFoundError, GatedRepoError, RepositoryNotFoundError,
                                            RevisionNotFoundError)
    except ImportError as e:
        raise ConfigError("--hf needs huggingface_hub: pip install huggingface_hub") from e
    try:
        path = hf_hub_download(repo_id, "config.json", revision=revision)
    except GatedRepoError as e:
        raise ConfigError(
            f"{repo_id} is gated. Accept its license at https://huggingface.co/{repo_id} with your account, then "
            f"log in (`hf auth login`) or set HF_TOKEN. Alternatively download config.json yourself and pass "
            f"--config, or describe the architecture manually (--params --layers ...).") from e
    except RepositoryNotFoundError as e:
        raise ConfigError(f"{repo_id}: repository not found (typo, or private and you are not logged in).") from e
    except RevisionNotFoundError as e:
        raise ConfigError(f"{repo_id}: revision {revision!r} not found.") from e
    except EntryNotFoundError as e:
        raise ConfigError(f"{repo_id} has no config.json (GGUF-only repos: use --config or manual arguments).") from e
    except OSError as e:  # includes connection errors and offline mode
        raise ConfigError(f"could not fetch config.json for {repo_id}: {e}. Offline? Use --config.") from e
    return json.loads(Path(path).read_text(encoding="utf-8"))


def spec_from_args(a: argparse.Namespace) -> tuple[vram.ModelSpec, dict | None]:
    """Build the ModelSpec from exactly one source: --hf, --config, --example or manual arguments."""
    if a.hf or a.config:
        cfg = load_hf_config(a.hf, a.revision) if a.hf else json.loads(Path(a.config).read_text(encoding="utf-8"))
        return vram.from_hf_config(cfg, name=a.hf or Path(a.config).stem, params=a.params), cfg
    if a.example:
        if a.example not in vram.EXAMPLES:
            raise ConfigError(f"unknown example {a.example!r}; choose from {list(vram.EXAMPLES)}")
        return vram.EXAMPLES[a.example], None
    missing = [f"--{n.replace('_', '-')}" for n in ("params", "layers", "hidden", "heads", "kv_heads", "vocab")
               if getattr(a, n) is None]
    if missing:
        raise ConfigError("give --hf, --config or --example, or describe the model manually; missing: " + " ".join(missing))
    return vram.ModelSpec(name="manual", params=a.params, layers=a.layers, hidden=a.hidden, heads=a.heads,
                          kv_heads=a.kv_heads, head_dim=a.head_dim or a.hidden // a.heads, vocab=a.vocab,
                          intermediate=a.intermediate or 0, tied_embeddings=a.tied), None


def estimate_row(spec: vram.ModelSpec, weights: str, kv_dtype: str, context: int, sequences: int = 1,
                 budget_gib: float | None = None, overhead_gib: float = 0.6, prefill_chunk: int | None = 512,
                 fragmentation: float = 0.05) -> dict:
    """One configuration -> flat dict of the COLUMNS. `sequences` = batch size x concurrent requests."""
    kw = dict(weight_format=weights, kv_dtype=kv_dtype, batch=sequences, prefill_chunk=prefill_chunk,
              runtime_overhead_gib=overhead_gib, fragmentation=fragmentation)
    e = vram.estimate(spec, context=context, budget_gib=budget_gib, **kw)
    return {"weights": weights, "kv_dtype": kv_dtype, "context": context, "sequences": sequences,
            "weights_gib": e.weights_gib, "kv_gib": e.kv_cache_gib,
            "additional_gib": e.activations_gib + e.overhead_gib, "total_gib": e.total_gib, "fits": e.fits,
            "headroom_gib": e.headroom_gib,
            "max_context": vram.max_context(spec, budget_gib, **kw) if budget_gib else None}


def compare_rows(spec: vram.ModelSpec, weights: list[str], kv_dtypes: list[str], contexts: list[int],
                 **kw) -> list[dict]:
    return [estimate_row(spec, w, k, c, **kw) for w in weights for k in kv_dtypes for c in contexts]


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.2f}"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    return "-" if v is None else str(v)


def to_markdown(rows: list[dict], columns: list[str] = COLUMNS) -> str:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def to_csv(rows: list[dict], columns: list[str] = COLUMNS) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def describe(spec: vram.ModelSpec, cfg: dict | None) -> str:
    kv_shape = (f"MLA latent {spec.kv_dim_override}/token/layer" if spec.kv_dim_override
                else f"{spec.kv_heads} KV heads x head_dim {spec.head_dim}")
    s = (f"{spec.name}: {spec.params / 1e9:.2f}B params, {spec.layers} layers, {spec.heads} query heads, {kv_shape}"
         + (f", {spec.sliding_layers} sliding-window layers (window {spec.sliding_window})" if spec.sliding_layers else "")
         + (f", MoE active {spec.active_params / 1e9:.1f}B" if spec.active_params else ""))
    if cfg:
        c = cfg.get("text_config", cfg)
        if c.get("max_position_embeddings"):
            s += f"\n  trained max context (max_position_embeddings): {c['max_position_embeddings']}"
    return s


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    src = common.add_argument_group("model source (pick one)")
    src.add_argument("--hf", metavar="REPO_ID", help="Hugging Face repo id; downloads config.json only")
    src.add_argument("--revision", help="branch / tag / commit for --hf")
    src.add_argument("--config", help="path to a config.json")
    src.add_argument("--example", help=f"built-in architecture: {', '.join(vram.EXAMPLES)}")
    man = common.add_argument_group("manual architecture")
    man.add_argument("--params", type=float, help="total parameters, e.g. 8.03e9 (also overrides the config's count)")
    man.add_argument("--layers", type=int)
    man.add_argument("--hidden", type=int)
    man.add_argument("--heads", type=int, help="query heads")
    man.add_argument("--kv-heads", type=int, help="key/value heads (= heads for MHA, 1 for MQA)")
    man.add_argument("--head-dim", type=int, help="default hidden/heads")
    man.add_argument("--vocab", type=int)
    man.add_argument("--intermediate", type=int, help="MLP width (activation heuristic only)")
    man.add_argument("--tied", action="store_true", help="input embedding and lm_head share one matrix")
    run = common.add_argument_group("runtime")
    run.add_argument("--batch", type=int, default=1, help="sequences per forward pass")
    run.add_argument("--concurrent", type=int, default=1, help="concurrent requests (each needs its own KV cache)")
    run.add_argument("--budget", type=float, help="GPU memory you can use, GiB (e.g. 6, 8, 24, 80)")
    run.add_argument("--overhead", type=float, default=0.6, help="CUDA context + libraries, GiB (calibrate: Lesson 6.3)")
    run.add_argument("--prefill-chunk", type=int, default=512,
                     help="tokens per forward pass in prefill (llama.cpp -ub; 0 = whole prompt, as plain Transformers)")
    run.add_argument("--fragmentation", type=float, default=0.05)

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", parents=[common], help="one configuration")
    e.add_argument("--weights", type=weight_name, default="bf16")
    e.add_argument("--kv-dtype", type=kv_name, default="fp16")
    e.add_argument("--context", type=int, default=4096, help="tokens per sequence (prompt + output)")
    e.add_argument("--json", action="store_true", help="print the result as JSON")
    c = sub.add_parser("compare", parents=[common], help="memory-budget table over several configurations")
    c.add_argument("--weights", type=weight_name, nargs="+", default=["bf16", "q8_0", "q4_k_m"])
    c.add_argument("--kv-dtypes", type=kv_name, nargs="+", default=["fp16", "q8_0"])
    c.add_argument("--contexts", type=int, nargs="+", default=[4096, 16384, 32768])
    c.add_argument("--format", choices=["md", "csv"], default="md")
    c.add_argument("--out", help="write the table to this file as well")
    c.add_argument("--only-fits", action="store_true", help="hide configurations that exceed --budget")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        spec, cfg = spec_from_args(a)
    except (ConfigError, FileNotFoundError, KeyError, json.JSONDecodeError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    seqs = a.batch * a.concurrent
    kw = dict(sequences=seqs, budget_gib=a.budget, overhead_gib=a.overhead,
              prefill_chunk=a.prefill_chunk or None, fragmentation=a.fragmentation)
    print(describe(spec, cfg))
    if a.cmd == "estimate":
        r = estimate_row(spec, a.weights, a.kv_dtype, a.context, **kw)
        if a.json:
            print(json.dumps(r, indent=2))
            return 0
        per_tok = vram.kv_cache_bytes(spec, a.context, a.kv_dtype) / a.context
        print(f"  weights {a.weights}, KV {a.kv_dtype}, context {a.context}, sequences {seqs} "
              f"(batch {a.batch} x concurrent {a.concurrent})\n"
              f"  weights     {r['weights_gib']:8.2f} GiB\n"
              f"  KV cache    {r['kv_gib']:8.2f} GiB   ({per_tok / 1024:.1f} KiB/token/sequence averaged over the context)\n"
              f"  additional  {r['additional_gib']:8.2f} GiB   (activations + fragmentation + {a.overhead} GiB runtime)\n"
              f"  TOTAL       {r['total_gib']:8.2f} GiB   (estimate)")
        if a.budget:
            print(f"  budget {a.budget} GiB -> fits: {_fmt(r['fits'])}, headroom {r['headroom_gib']:+.2f} GiB, "
                  f"max affordable context at these settings: {r['max_context']} tokens/sequence")
        trained = (cfg or {}).get("text_config", cfg or {}).get("max_position_embeddings")
        if trained and max(a.context, r["max_context"] or 0) > trained:
            print(f"  note: the model was trained for {trained} tokens; memory is not the only limit on context")
        return 0
    rows = compare_rows(spec, a.weights, a.kv_dtypes, a.contexts, **kw)
    if a.only_fits and a.budget:
        rows = [r for r in rows if r["fits"]]
    text = to_markdown(rows) if a.format == "md" else to_csv(rows)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(f"(written to {a.out})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
