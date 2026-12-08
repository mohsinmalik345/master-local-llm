"""P4: turn ~/llm-lab/results/kv_cache_experiment.jsonl into Markdown tables and two plots
(VRAM vs context, decode tokens/s vs context). Uses the LATEST record for each configuration.

    python projects/p4-kv-cache-experiment/report.py --plots-dir projects/p4-kv-cache-experiment/plots
"""
import argparse
from pathlib import Path

from llmlab.measure import load_results


def latest(records, part, key):
    """Keep the newest record per configuration key (records are appended in time order)."""
    out = {}
    for r in records:
        if r["result"].get("part") == part:
            out[key(r["config"])] = r
    return list(out.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plots-dir", help="write PNG plots here (needs matplotlib)")
    a = ap.parse_args()
    recs = load_results("kv_cache_experiment")
    if not recs:
        raise SystemExit("no results yet: run kv_experiment_hf.py / kv_experiment_llamacpp.py first")

    ctx = sorted(latest(recs, "context", lambda c: c["context"]), key=lambda r: r["config"]["context"])
    if ctx:
        print("## Transformers: KV measured vs predicted, peak memory, speed (BF16, batch 1)\n")
        print("| context | KV measured MiB | KV predicted MiB | peak allocated GiB | prefill tok/s | decode tok/s |")
        print("|---|---|---|---|---|---|")
        for r in ctx:
            x = r["result"]
            print(f"| {r['config']['context']} | {x['kv_bytes'] / 2**20:.1f} | {x['kv_pred_bytes'] / 2**20:.1f} | "
                  f"{x['peak_alloc_gib']:.3f} | {x['prefill_tok_s']:.0f} | {x['decode_tok_s']:.1f} |")

    mem = latest(recs, "memory", lambda c: (c["context"], c["ctk"]))
    if mem:
        print("\n## llama.cpp: KV buffer (MiB) by KV type\n")
        types = sorted({r["config"]["ctk"] for r in mem}, key=["f16", "q8_0", "q4_0"].index)
        print("| context | " + " | ".join(types) + " |\n|---|" + "---|" * len(types))
        for c in sorted({r["config"]["context"] for r in mem}):
            row = {r["config"]["ctk"]: r["result"]["kv_mib"] for r in mem if r["config"]["context"] == c}
            print(f"| {c} | " + " | ".join(f"{row.get(t, float('nan')):.1f}" for t in types) + " |")

    speed = latest(recs, "speed", lambda c: (c["depth"], c["ctk"]))
    if speed:
        print("\n## llama.cpp: decode tok/s vs KV depth\n")
        types = sorted({r["config"]["ctk"] for r in speed}, key=["f16", "q8_0", "q4_0"].index)
        print("| depth | " + " | ".join(types) + " |\n|---|" + "---|" * len(types))
        for d in sorted({r["config"]["depth"] for r in speed}):
            row = {r["config"]["ctk"]: r["result"]["decode_tok_s"] for r in speed if r["config"]["depth"] == d}
            print(f"| {d} | " + " | ".join(f"{row.get(t, float('nan')):.0f}" for t in types) + " |")

    for part, title, cols in [("ppl", "llama.cpp perplexity by KV type", ["ctk", "ctv"]),
                              ("kvdtype", "Transformers: accuracy vs KV cache precision", ["kv_cache"])]:
        rows = latest(recs, part, lambda c: tuple(c[k] for k in cols))
        if rows:
            print(f"\n## {title}\n")
            for r in rows:
                x = r["result"]
                print("- " + " / ".join(str(r["config"][k]) for k in cols) + ": " +
                      ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in x.items()
                                if k != "part"))

    if a.plots_dir:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out = Path(a.plots_dir)
        out.mkdir(parents=True, exist_ok=True)
        if ctx:
            fig, ax = plt.subplots(figsize=(6, 4))
            cs = [r["config"]["context"] for r in ctx]
            ax.plot(cs, [r["result"]["kv_bytes"] / 2**20 for r in ctx], "o-", label="KV measured (Transformers)")
            ax.plot(cs, [r["result"]["kv_pred_bytes"] / 2**20 for r in ctx], "x--", label="KV predicted")
            ax.plot(cs, [r["result"]["peak_alloc_gib"] * 1024 for r in ctx], "s-", label="peak allocated")
            ax.set(xscale="log", xlabel="context (tokens)", ylabel="MiB", title="Qwen2.5-0.5B memory vs context")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / "vram_vs_context.png", dpi=120)
        if speed:
            fig, ax = plt.subplots(figsize=(6, 4))
            for t in ["f16", "q8_0", "q4_0"]:
                pts = sorted((r["config"]["depth"], r["result"]["decode_tok_s"]) for r in speed if r["config"]["ctk"] == t)
                if pts:
                    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"llama.cpp KV {t}")
            if ctx:
                ax.plot([r["config"]["context"] for r in ctx], [r["result"]["decode_tok_s"] for r in ctx], "s--",
                        label="Transformers BF16")
            ax.set(xlabel="tokens already in the KV cache", ylabel="decode tokens/s", title="Decode speed vs context")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / "decode_vs_context.png", dpi=120)
        print(f"\nplots written to {out}")


if __name__ == "__main__":
    main()
