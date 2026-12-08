"""Shared helpers for the Local LLM Engineering Course.

- llmlab.paths    : where large artifacts (models, binaries, results) live
- llmlab.hardware : hardware/software detection used by the diagnostic script and by every experiment log
- llmlab.measure  : timing, VRAM, and generation-latency measurement
- llmlab.vram     : the VRAM / KV-cache estimator (Module 6, Project 3, final project)
"""

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
