"""Project 2: turn ~/llm-lab/results/quant_lab.jsonl into one results table (Markdown), latest run per variant.

Run:  python projects/p2-quantization-lab/report.py   [--out ~/llm-lab/results/quant_lab_table.md]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab_config as C  # noqa: E402
from llmlab.measure import load_results  # noqa: E402
from llmlab.paths import results_dir  # noqa: E402


def fmt(v, spec):
    return "—" if v is None else format(v, spec)


def table(records):
    latest = {}
    for r in records:                                   # file order = time order; keep the last of each variant
        latest[(r["config"]["runtime"], r["config"]["variant"])] = r
    lines = ["| runtime | variant | weights (GiB) | ppl | Δppl vs own baseline | KL vs baseline | top-1 agree |"
             " prefill tok/s | decode tok/s | greedy match (tokens of 48) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(latest.values(), key=lambda r: (r["config"]["runtime"], -(r["result"].get("weights_gib") or 0)))
    for r in order:
        res, cfg = r["result"], r["config"]
        base = res.get("ppl_base")
        dppl = None if not base else 100 * (res["ppl"] / base - 1)
        match = res.get("greedy_match_tokens")
        lines.append(f"| {cfg['runtime']} | {cfg['variant']} | {fmt(res.get('weights_gib'), '.3f')} |"
                     f" {fmt(res.get('ppl'), '.3f')} | {fmt(dppl, '+.1f')}% | {fmt(res.get('kl_div'), '.4f')} |"
                     f" {fmt(res.get('top1_agree'), '.3f')} | {fmt(res.get('prefill_tok_s'), '.0f')} |"
                     f" {fmt(res.get('decode_tok_s'), '.1f')} | {match if match is not None else '—'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(results_dir() / f"{C.RESULT_NAME}_table.md"))
    args = ap.parse_args()
    recs = load_results(C.RESULT_NAME)
    if not recs:
        sys.exit(f"no records in {results_dir() / (C.RESULT_NAME + '.jsonl')}: run hf_quant_eval.py / gguf_quant_eval.py")
    md = table(recs)
    Path(args.out).write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\n({len(recs)} records; table written to {args.out}. Perplexities are comparable WITHIN a runtime only.)")


if __name__ == "__main__":
    main()
