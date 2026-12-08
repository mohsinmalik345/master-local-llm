# Local LLM Engineering Course

A hands-on course on how large language models work internally and how to run, optimise, evaluate and deploy
them on your own hardware, with technically justified decisions about **accuracy, quantization, VRAM, speed,
context length and cost**.

This course does not stop at "run `ollama pull`". You will:

- build a language model and a transformer block from scratch, and check your block against a real model;
- read a GPU datasheet and predict tokens/second before running anything;
- quantize a model a dozen ways and measure exactly what each format costs in memory, speed and quality;
- calculate whether a model fits your GPU, including its KV cache, before downloading it;
- profile inference and name the actual bottleneck;
- serve a model behind a streaming, authenticated, monitored API;
- build a tool that recommends a configuration for any model and GPU.

## Start here

1. **Set up** your environment: [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md) (≈30–60 min).
2. **Profile** your hardware: `python tools/hardware_diagnostic.py --bench`, then read
   [HARDWARE_PROFILING.md](HARDWARE_PROFILING.md). It tells you which track you are on.
3. **Check** that everything works: `python -m pytest tests -q`.
4. **Follow the roadmap**: [COURSE_ROADMAP.md](COURSE_ROADMAP.md). Begin with
   [Module 1](modules/01-llm-fundamentals/).
5. **Track** your progress in [PROGRESS_TRACKER.md](PROGRESS_TRACKER.md); look up terms in
   [GLOSSARY.md](GLOSSARY.md).

## Course map

| Level | Modules | Projects |
|---|---|---|
| **Beginner** | [01 LLM fundamentals](modules/01-llm-fundamentals/) · [02 Transformer architecture](modules/02-transformer-architecture/) | |
| **Intermediate** | [03 GPU architecture & memory](modules/03-gpu-architecture/) · [04 Numerical precision](modules/04-numerical-precision/) · [05 Quantization](modules/05-quantization/) · [06 VRAM calculation](modules/06-vram-calculation/) | [P2 Quantization lab](projects/p2-quantization-lab/) · [P3 VRAM calculator](projects/p3-vram-calculator/) |
| **Advanced** | [07 KV cache](modules/07-kv-cache/) · [08 Attention & inference optimization](modules/08-inference-optimization/) · [09 Runtimes](modules/09-runtimes/) · [10 Loading models](modules/10-loading-models/) | [P1 Basic runner](projects/p1-basic-runner/) · [P4 KV-cache experiment](projects/p4-kv-cache-experiment/) · [P5 Inference benchmark](projects/p5-inference-benchmark/) |
| **Expert** | [11 Fine-tuning](modules/11-fine-tuning/) · [12 Evaluation](modules/12-evaluation/) · [13 Performance engineering](modules/13-performance-engineering/) · [14 Multi-GPU](modules/14-multi-gpu/) · [15 Deployment](modules/15-deployment/) · [16 Selection](modules/16-selection/) | [P6 Limited-GPU optimization](projects/p6-limited-gpu-optimization/) · [P7 Local LLM API](projects/p7-local-llm-api/) · [P8 Dashboard](projects/p8-dashboard/) · [Final: optimization platform](projects/final-optimization-platform/) |

## How every lesson is built

Each lesson has ten fixed sections ([LESSON_TEMPLATE.md](LESSON_TEMPLATE.md)): learning objectives → concept →
internal mechanics → mathematics → runnable implementation → performance implications → experiments → common
mistakes → best practices → knowledge checks. Code lives in each module's `code/` folder and prints the numbers
the lesson discusses. Outputs labelled **"reference machine"** were measured on an RTX 1000 Ada Laptop GPU
(6 GiB) under Windows 11. Your absolute numbers will differ; the ratios and trends are what the lesson teaches.

Steps that need hardware or software you may not have are marked **🔒 Requires: …**, with the exact command to
run later and an alternative you can run now (CPU, a smaller model, or a simulation).

## Repository layout

```
local-llm-engineering-course/
├── README.md  COURSE_ROADMAP.md  PROGRESS_TRACKER.md  GLOSSARY.md
├── ENVIRONMENT_SETUP.md  HARDWARE_PROFILING.md  LESSON_TEMPLATE.md  REFERENCES.md
├── requirements.txt  pyproject.toml        # `pip install -e .` installs the llmlab helper package
├── llmlab/                                  # shared code used by all modules and projects
│   ├── hardware.py   # hardware/software detection (also saved with every experiment result)
│   ├── measure.py    # synchronized timers, VRAM tracking, TTFT / decode tok/s, result logging
│   ├── vram.py       # weight / KV-cache / activation memory estimator
│   └── paths.py      # where models, binaries and results live (~/llm-lab by default)
├── tools/
│   ├── hardware_diagnostic.py   # what can my machine do?
│   └── gpu_lock_run.py          # run a benchmark exclusively (no two jobs share the GPU)
├── modules/NN-topic/            # README.md + lessons (NN-*.md) + code/
├── projects/<project>/          # README.md + code
└── tests/                       # fast CPU-only tests: python -m pytest tests -q
```

Large artifacts (venv, GGUF files, llama.cpp binaries, results) go to `~/llm-lab` (`LLM_LAB_HOME`), never into
this folder.

## Principles the course follows

1. **Concept before abstraction.** Every mechanism is first implemented in a few lines of plain PyTorch, then
   used through production libraries.
2. **Numbers, not adjectives.** "Saves memory" is never enough: the lesson states how many bytes, why, what
   overhead remains, and what it costs in quality.
3. **Theory vs measurement.** Every optimisation lists its theoretical gain and the gain measured on real
   hardware, and explains the gap.
4. **Reproducibility.** Every experiment records model and revision, precision, runtime and version, GPU, driver,
   context, batch, KV dtype and generation parameters (`llmlab.measure.save_result` does this automatically).
5. **No universal answers.** No quantization level, runtime or model size is "best". The course teaches how to
   decide for a given model, GPU, workload and accuracy requirement.
