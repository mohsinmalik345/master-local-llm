"""Streamlit UI for the optimization platform. Run:  streamlit run app.py
All logic lives in platform_core.py; this file only collects inputs and renders the result."""
import json

import pandas as pd
import streamlit as st

from llmlab import DEFAULT_MODEL, hardware, vram
from platform_core import KV_DTYPES, Hardware, analyze, detect_hardware, load_measured, load_model_spec

st.set_page_config(page_title="Local LLM optimization platform", layout="wide")
st.title("Local LLM optimization platform")
st.caption("Estimates from llmlab.vram. Speeds are THEORETICAL memory-bandwidth upper bounds: real engines "
           "reach roughly 50-85% of them. Calibrate with the benchmark plan below.")

with st.sidebar:
    st.header("Model")
    src = st.radio("Source", ["Built-in example", "Hugging Face repo id", "Manual"])
    manual = None
    if src == "Built-in example":
        model = st.selectbox("Model", list(vram.EXAMPLES), index=list(vram.EXAMPLES).index("Llama-3.1-8B"))
    elif src == "Hugging Face repo id":
        model = st.text_input("Repo id (downloads config.json only)", DEFAULT_MODEL)
    else:
        model = "manual"
        manual = (st.text_area("ModelSpec fields (JSON)", json.dumps(
            {"name": "my-model", "params": 7e9, "layers": 32, "hidden": 4096, "heads": 32, "kv_heads": 8,
             "head_dim": 128, "vocab": 32000, "intermediate": 14336}, indent=1), height=230))

    st.header("Hardware")
    if st.checkbox("Auto-detect this machine", value=False):
        hw_args = None
        auto = detect_hardware(st.cache_data(hardware.collect)())
        st.write(f"Detected: **{auto.name}** ({auto.kind}, {auto.n_gpus} x {auto.gpu_vram_gib:.1f} GiB, "
                 f"RAM {auto.ram_gib:.0f} GiB)")
    else:
        kind = st.selectbox("Kind", ["nvidia", "apple", "cpu"])
        hw_args = (kind, st.number_input("GPU memory per GPU (GiB; Apple: 0 = 70% of RAM)", 0.0, 512.0,
                                            8.0 if kind == "nvidia" else 0.0),
                      int(st.number_input("GPUs", 1, 16, 1)), None, st.number_input("System RAM (GiB)", 1.0, 2048.0, 32.0),
                      None, st.selectbox("OS", ["linux", "windows", "wsl", "mac"]),
                      st.number_input("Compute capability (0 = unknown)", 0.0, 13.0, 8.9) or None)
    gpu_bw = st.number_input("GPU / unified memory bandwidth (GB/s)", 0.0, 10000.0, 272.0) or None
    ram_bw = st.number_input("System RAM bandwidth (GB/s)", 0.0, 2000.0, 60.0) or None

    st.header("Workload")
    context = int(st.number_input("Context per user (tokens)", 256, 1_048_576, 8192, step=1024))
    users = int(st.number_input("Concurrent users", 1, 1024, 1))
    kv_dtype = st.selectbox("KV cache dtype", list(KV_DTYPES) + ["fp8"])
    use_case = st.selectbox("Use case", ["chat", "serve", "finetune"])

try:
    spec, native = load_model_spec(model, json.loads(manual) if manual else None)
    hw = Hardware(*hw_args) if hw_args else auto
    hw.gpu_bandwidth_gbs, hw.ram_bandwidth_gbs = gpu_bw, ram_bw
    r = analyze(spec, hw, context, users, kv_dtype, use_case, native)
except (ValueError, RuntimeError, TypeError) as e:
    st.error(str(e))
    st.stop()

for w in r["warnings"]:
    st.warning(w)
st.subheader(f"{spec.name}: {spec.params / 1e9:.2f}B params, {spec.layers} layers, {spec.kv_heads} KV heads")
for k, v in r["answers"].items():
    st.markdown(f"**{k.replace('_', ' ').capitalize()}?** {v}")

st.subheader("Formats ranked (quality tier, then theoretical speed)")
st.dataframe(pd.DataFrame([{**{k: v for k, v in q.items() if k not in ("decode_tok_s_upper_bound", "runtimes")},
                            "decode tok/s (theoretical bound)": ", ".join(f"{a}={b}" for a, b in
                                                                         q["decode_tok_s_upper_bound"].items()),
                            "runtimes": "; ".join(q["runtimes"])} for q in r["quants"]]), width="stretch")
st.subheader("KV cache (GiB) by context and dtype")
st.dataframe(pd.DataFrame(r["kv_table"]), width="stretch")
st.subheader("Benchmark plan")
for i, s in enumerate(r["bench_plan"], 1):
    st.markdown(f"{i}. {s['step']}")
    st.code(s["cmd"], language="bash")
st.subheader("Measured results beside the predictions")
for name, recs in load_measured(spec.name).items():
    st.markdown(f"**{name}** ({len(recs)} records)")
    if recs:
        st.dataframe(pd.DataFrame(recs), width="stretch")
