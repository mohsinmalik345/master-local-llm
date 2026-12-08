# Lesson template

Every lesson in this course follows the same ten sections, in this order. Use it if you extend the course.

```markdown
# Lesson X.Y — Title

> **Track notes:** which hardware tracks can run the code (NVIDIA Linux / NVIDIA Windows / WSL2 / Apple / CPU),
> and what to change for each. **Prerequisites:** lessons this depends on. **Effort:** estimated hours.

## 1. Learning objectives
## 2. Conceptual explanation
## 3. Internal mechanics
## 4. Mathematics
   (every variable defined; at least one worked numerical example)
## 5. Practical implementation
   (runnable code in ./code, the exact command, and the output it produced on the reference machine)
## 6. Performance implications
   (accuracy, VRAM, RAM, speed, latency, throughput -- with numbers, theoretical vs measured)
## 7. Experiments
   (what to change, what to record, what you should observe and why)
## 8. Common mistakes
## 9. Best practices
## 10. Knowledge checks
   (questions + small implementation exercises; answers in a collapsible <details> block)

## References
```

## Conventions

- **Reference machine.** Outputs labelled "reference machine" were produced on: NVIDIA RTX 1000 Ada Laptop GPU
  (6 GiB GDDR6, compute capability 8.9, measured copy bandwidth ~134–165 GB/s depending on benchmark, see HARDWARE_PROFILING.md), Intel Core Ultra 7 165H, 32 GB RAM,
  Windows 11, Python 3.11, torch 2.8.0+cu128, transformers 5.25. Your numbers will differ; the *ratios* and
  *trends* are what the lesson teaches.
- **Units.** Memory in GiB (2^30 bytes) unless marked GB (10^9). Bandwidth in GB/s (10^9 bytes/s), as datasheets do.
- **Default lab model.** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0, ungated, GQA + RoPE + SwiGLU + RMSNorm: the
  same building blocks as Llama-3/Qwen3/Mistral at 1/16th the size). Swap in a larger model via `--model`.
- **Facts vs heuristics.** Exact arithmetic is stated as such; engineering rules of thumb are marked *heuristic*.
- **Hardware-gated steps** are marked `🔒 Requires: <hardware/software>` and always come with a CPU or
  smaller-GPU alternative, or a clearly labelled command to run later.
