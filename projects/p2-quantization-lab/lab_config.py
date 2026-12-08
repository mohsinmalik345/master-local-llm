"""Settings shared by every Project 2 script, so the Transformers and llama.cpp runs see identical inputs."""
import sys
from pathlib import Path

# quantlib (perplexity / KL helpers, WikiText-2 loader) lives with Module 5's code
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "modules" / "05-quantization" / "code"))

RESULT_NAME = "quant_lab"          # ~/llm-lab/results/quant_lab.jsonl -- read by Project 8's dashboard
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"   # Qwen/Qwen2.5-0.5B-Instruct snapshot used here
EVAL_TOKENS = 8192                 # first 8,192 WikiText-2 test tokens
WINDOW, STRIDE = 512, 256          # HF sliding window (score the last 256 tokens of each 512-token window)
LLAMA_CHUNKS = 16                  # llama-perplexity: 16 chunks x 512 = the same 8,192 tokens
SPEED_PROMPT_TOKENS = 512          # prefill length for TTFT
SPEED_NEW_TOKENS = 128             # decode length for tok/s
GEN_NEW_TOKENS = 48                # greedy continuation length for the side-by-side outputs

# Chat-formatted (ChatML, Qwen2.5's template) so both runtimes receive the exact same string.
_SYS = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
PROMPTS = [_SYS + f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" for q in (
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "What is 17 multiplied by 23? Answer with the number only.",
)]
