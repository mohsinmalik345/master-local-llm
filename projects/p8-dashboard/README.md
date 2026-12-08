# P8 — Accuracy vs performance dashboard

> **After:** Module 12 · **Builds on:** M12 (evaluation framework), P2 (quantization lab), P5 (inference benchmark),
> P4 (KV-cache experiment) · **Effort:** 4–6 h · **Tracks:** any (Streamlit + pandas + matplotlib; no GPU needed)

## Goal

Every experiment in this course appends records to `~/llm-lab/results/<name>.jsonl` via
`llmlab.measure.save_result`. Individually they answer narrow questions ("how fast is Q4_K_M in llama-server?",
"how much MMLU does NF4 lose?"). The engineering decision — *which configuration should I deploy?* — needs them on
one screen: **quality vs VRAM vs speed vs latency**, with the **Pareto frontier** (the configurations no other
configuration beats on both axes) highlighted. This project builds that dashboard.

## Background

- **Pareto frontier.** For a cost axis (VRAM, latency) and a quality axis (accuracy; or perplexity / KL where lower
  is better), configuration X *dominates* Y if X is at least as good on both axes and strictly better on one. The
  frontier is the set of non-dominated configurations; everything else is a configuration you should never pick.
  Sorting by cost and keeping each point whose quality beats every cheaper point gives the frontier in
  `O(n log n)`.
- **Heterogeneous logs.** Different authors and experiments name fields differently (`ttft_s` vs `ttft_s_mean` vs
  `ttft_ms`; `quant` vs `precision` vs a GGUF file name). A dashboard that silently drops records with unexpected
  keys is worse than none. The data layer therefore maps known aliases onto canonical columns *and keeps every
  original field*, reports per-source record counts and malformed lines, and never crashes on missing files.
- **Do not over-read the plot.** A point is one measurement on one machine. Accuracy has a confidence interval
  (lesson 12.3); speed has run-to-run variance (Module 13). Use the table's CI columns and the McNemar report from
  `eval_framework.py --report` before calling one configuration better than another.

## Architecture

```
~/llm-lab/results/                    projects/p8-dashboard/
  quant_lab.jsonl          ┐            dashboard_data.py   (pure pandas, unit-tested)
  eval_framework.jsonl     ├──read──►     read_jsonl()  -> records, malformed count
  inference_benchmark.jsonl│              normalize()   -> flatten config/result, ALIASES -> canonical columns
  kv_cache_experiment.jsonl┘              load_all()    -> one DataFrame + status per source
                                          pareto_front(df, cost, quality)
                                        app.py              (Streamlit UI)
                                          sidebar: results dir, experiments, filters (model/quant/runtime/kv/gpu)
                                          scatter + Pareto line, frontier table, full table (raw fields optional)
                                        sample_results/     (real records for a demo without running anything)
tests/test_eval.py  -> data layer tests (missing/partial files, aliases, ms->s, unknown keys, Pareto)
```

Canonical columns (first matching alias wins; see `ALIASES` in `dashboard_data.py`):

| column | aliases (examples) | better |
|---|---|---|
| `model`, `quant`, `runtime`, `kv_cache`, `context` | `config.model`/`gguf`; `config.quant`/`precision`/`dtype` (or the type in a GGUF filename); `config.runtime`/`backend`/`framework`; `config.kv_cache_type`/`ctk` | — |
| `quality` | `result.quality`, `accuracy`, `mmlu_acc`, `acc`, `score`, `strict_em` | higher |
| `ppl`, `kl` | `result.ppl`/`perplexity`; `result.kl`/`mean_kl_vs_bf16` | lower |
| `vram_gib` | `result.vram_gib`, `peak_vram_gib`, `device_used_gib`, `peak_alloc_gib`, `peak_gb` | lower |
| `tok_s` | `result.decode_tok_s`, `decode_tok_s_mean`, `tok_s`, `aggregate_tok_s_mean` | higher |
| `ttft_s`, `latency_s` | `result.ttft_s`/`ttft_s_mean` (or `ttft_ms` ÷ 1000); `latency_s`/`total_gen_s`/`total_s` | lower |

## Step-by-step build

1. **Read robustly.** `read_jsonl(path)` returns `(records, malformed_lines)`; a missing file is `([], 0)`, a
   half-written last line (an experiment still running) is skipped and counted.
2. **Flatten.** `flatten()` turns `{"config": {"model": ...}, "result": {"ppl": ...}}` into
   `config.model`, `result.ppl`; lists become JSON strings so the table can show them; `hardware` is reduced to the
   GPU name.
3. **Canonicalise.** For each canonical column take the first non-empty alias; convert milliseconds to seconds; fall
   back to the quant type in a GGUF file name (`...-q4_k_m.gguf` → `q4_k_m`). Numeric columns are coerced with
   `errors="coerce"` so a stray string never breaks a plot.
4. **Pareto.** `pareto_front(df, cost, quality)` drops rows missing either value, flips signs for
   lower-is-better quality (ppl, kl) and higher-is-better cost (tok/s), sorts by cost and sweeps.
5. **UI.** `app.py` adds the sidebar (results directory, "use bundled sample data", experiment selection, filters),
   axis pickers, the scatter (coloured by runtime/quant/model/source/kv-cache) with the frontier as a dashed line and
   labels, the frontier table, and the full table with an option to show every raw field.
6. **Test** the data layer (no Streamlit needed): `python -m pytest tests/test_eval.py -q`.

## How to run

```bash
# from the course root, lab venv
streamlit run projects/p8-dashboard/app.py                                   # reads ~/llm-lab/results
streamlit run projects/p8-dashboard/app.py -- --results-dir projects/p8-dashboard/sample_results
python -m pytest tests/test_eval.py -q
```

Headless check (what the reference machine ran to verify it starts; stop it with Ctrl+C or by killing the process):

```bash
streamlit run projects/p8-dashboard/app.py --server.headless true --server.port 8599
curl -s http://localhost:8599/_stcore/health      # -> ok
```

## Expected output (reference machine)

*Not yet recorded on the reference machine:* no dashboard output has been captured for this README yet. Run the
commands above (after the Module 12 lab and the other projects have logged results, or with the bundled sample data) to
produce it.

## Extension ideas

- Error bars: plot `accuracy_ci` from `eval_framework` as vertical error bars, and only draw the frontier through
  points whose CIs do not overlap.
- A third axis: bubble size = load time or context length.
- Join `inference_benchmark` speed rows with `eval_framework` quality rows on (model, quant, runtime) to get one
  point per configuration with both axes from different experiments.
- Export the frontier as a Markdown table for a decision record.
- Watch mode: `st.cache_data(ttl=30)` already re-reads files every 30 s; add an auto-refresh toggle.

## Evaluation rubric

| Criterion | Points |
|---|---|
| Loads all four sources; missing/partial files and unknown keys handled without crashing, with visible status | 25 |
| Correct canonical mapping incl. unit conversion, with unit tests | 20 |
| Correct Pareto frontier for both higher- and lower-is-better metrics, tested | 20 |
| Filters, axis selection, table with raw fields | 15 |
| Honest presentation: units on axes, which direction is better, CI/variance caveats | 10 |
| Starts headless; README reproducible | 10 |

## References

- Streamlit API reference — https://docs.streamlit.io/develop/api-reference
- pandas — https://pandas.pydata.org/docs/
- Dutta et al., *Accuracy is Not All You Need*, 2024 — https://arxiv.org/abs/2407.09141
- Module 12 lesson 12.4 (the framework that produces `eval_framework.jsonl`)
