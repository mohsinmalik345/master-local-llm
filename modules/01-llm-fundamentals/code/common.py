"""Small helpers shared by the Module 1 scripts: device choice and model loading with clear errors."""
import sys


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            sys.exit("--device cuda requested but CUDA is not available (CPU-only torch build or no NVIDIA GPU). "
                     "Use --device cpu.")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, device: str, dtype: str = "auto"):
    """Load tokenizer + causal LM. dtype 'auto': bfloat16 on CUDA, float32 elsewhere (CPU bf16 matmuls are slow)."""
    import torch
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("transformers is not installed: pip install transformers")
    if dtype == "auto":
        dtype = "bfloat16" if device == "cuda" else "float32"
    try:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device).eval()
    except OSError as e:
        sys.exit(f"Could not load '{name}': {e}\nCheck the name, your network, or set HF_HUB_OFFLINE=1 if it is cached.")
    return tok, model
