"""P8 — Accuracy vs performance dashboard.

    streamlit run projects/p8-dashboard/app.py
    streamlit run projects/p8-dashboard/app.py -- --results-dir projects/p8-dashboard/sample_results

Reads the JSONL logs written by llmlab.measure.save_result for quant_lab (P2), eval_framework (M12.4),
inference_benchmark (P5) and kv_cache_experiment (P4/M07), normalises them (dashboard_data.py) and shows
quality vs VRAM / speed / latency with Pareto frontiers, filters and the raw table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dashboard_data import LOWER_IS_BETTER, SOURCES, load_all, pareto_front  # noqa: E402

HERE = Path(__file__).resolve().parent
LABELS = {"quality": "quality (accuracy, higher = better)", "ppl": "perplexity (lower = better)",
          "kl": "KL vs baseline (lower = better)", "vram_gib": "VRAM / peak memory (GiB)",
          "tok_s": "decode speed (tok/s)", "ttft_s": "time to first token (s)", "latency_s": "total latency (s)",
          "load_s": "load time (s)"}


def default_dir() -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None)
    args, _ = ap.parse_known_args(sys.argv[1:])
    if args.results_dir:
        return args.results_dir
    try:
        from llmlab.paths import results_dir
        return str(results_dir())
    except ImportError:
        return str(HERE / "sample_results")


@st.cache_data(ttl=30)
def cached_load(path: str, sources: tuple):
    return load_all(path, list(sources))


def scatter(df, x, y, colour):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    groups = df.groupby(colour, dropna=False) if colour in df else [("all", df)]
    for name, g in groups:
        ax.scatter(g[x], g[y], label=str(name), s=40, alpha=0.8)
    front = pareto_front(df, x, y)
    if len(front) > 1:
        f = front.sort_values(x)
        ax.plot(f[x], f[y], "k--", lw=1, label="Pareto frontier")
    for _, r in front.iterrows():
        ax.annotate(f"{r.get('quant', '')}", (r[x], r[y]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(LABELS.get(x, x)); ax.set_ylabel(LABELS.get(y, y))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig, front


def main():
    st.set_page_config(page_title="LLM accuracy vs performance", layout="wide")
    st.title("Local LLM: accuracy vs performance")
    with st.sidebar:
        path = st.text_input("Results directory", default_dir())
        if st.button("Use bundled sample data"):
            path = str(HERE / "sample_results")
        sources = st.multiselect("Experiments", SOURCES, default=SOURCES)
    df, status = cached_load(path, tuple(sources))
    st.caption(f"Reading `{path}`")
    st.dataframe([{"experiment": s, **v} for s, v in status.items()], hide_index=True)
    if df.empty:
        st.warning("No records found. Run an experiment (e.g. modules/12-evaluation/code/eval_framework.py) or use "
                   "the bundled sample data.")
        return

    with st.sidebar:
        filters = {}
        for col in ("model", "quant", "runtime", "kv_cache", "gpu"):
            if col in df:
                opts = sorted(df[col].dropna().astype(str).unique())
                filters[col] = st.multiselect(col, opts, default=opts)
    view = df
    for col, keep in filters.items():
        view = view[view[col].astype(str).isin(keep)]
    st.write(f"{len(view)} of {len(df)} records after filters")

    numeric = [c for c in LABELS if c in view and view[c].notna().any()]
    c1, c2, c3 = st.columns(3)
    y = c1.selectbox("Quality axis", [c for c in ("quality", "ppl", "kl") if c in numeric] or numeric)
    x = c2.selectbox("Cost axis", [c for c in ("vram_gib", "latency_s", "ttft_s", "tok_s", "load_s") if c in numeric]
                     or numeric)
    colour = c3.selectbox("Colour by", ["runtime", "quant", "model", "source", "kv_cache"])
    if not y or not x:
        st.info("The selected records have no numeric quality/cost fields to plot.")
    else:
        plot_df = view.dropna(subset=[x, y])
        if plot_df.empty:
            st.info(f"No record has both `{x}` and `{y}`. Different experiments log different fields; try "
                    "another pair (e.g. eval_framework has both quality and vram_gib).")
        else:
            fig, front = scatter(plot_df, x, y, colour)
            st.pyplot(fig)
            better = "lower" if y in LOWER_IS_BETTER else "higher"
            st.markdown(f"**Pareto frontier** ({better} `{y}` is better; "
                        f"{'higher' if x == 'tok_s' else 'lower'} `{x}` is better): configurations no other "
                        "configuration beats on both axes.")
            st.dataframe(front[[c for c in ("source", "model", "quant", "runtime", "kv_cache", x, y) if c in front]],
                         hide_index=True)

    st.subheader("All records")
    canon = ["source", "model", "quant", "runtime", "kv_cache", "context", *LABELS]
    extra = st.checkbox("Show every raw field (unknown keys included)")
    cols = list(view.columns) if extra else [c for c in canon if c in view]
    st.dataframe(view[cols], hide_index=True)


if __name__ == "__main__":
    main()
