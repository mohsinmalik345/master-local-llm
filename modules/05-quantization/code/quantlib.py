"""quantlib -- from-scratch quantization primitives for Module 5 (and Project 2).

Everything here is deliberately simple PyTorch/NumPy so you can read it next to the lesson text. Real kernels
pack bits and fuse dequantization into the matmul; this code *simulates* quantization ("fake quantization":
quantize, then immediately dequantize back to float) so we can measure the error each scheme introduces.

Conventions
-----------
* A linear layer's weight W has shape (out_features, in_features), exactly like torch.nn.Linear.
  y = x @ W.T, so one ROW of W produces one output channel.
* "per-channel" = one scale per output row. "per-group" = one scale per `group_size` consecutive weights
  inside a row (along in_features), which is how GPTQ/AWQ/bitsandbytes/GGUF all slice weights.
* Integer ranges: symmetric b-bit uses the *restricted* range [-(2^(b-1)-1), 2^(b-1)-1] so +x and -x round
  to mirror-image codes; asymmetric b-bit uses [0, 2^b - 1] plus an integer zero point.

Sections: 5.1 affine quantization + error metrics | 5.2 activations, LLM.int8(), FP8 | 5.3 GPTQ, AWQ |
5.4 NF4, HQQ | 5.5 GGML block formats (Q8_0, Q4_0, Q4_K) | evaluation helpers (perplexity, KL, top-1).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

# ======================================================================================================
# 5.1  Affine (uniform) quantization
# ======================================================================================================


def group_view(w: torch.Tensor, granularity: str, group_size: int = 128) -> torch.Tensor:
    """Reshape a 2-D weight so that each ROW of the result shares one scale (and zero point)."""
    if granularity == "tensor":
        return w.reshape(1, -1)
    if granularity == "channel":
        return w.reshape(w.shape[0], -1)
    if granularity == "group":
        if w.shape[-1] % group_size:
            raise ValueError(f"in_features={w.shape[-1]} is not divisible by group_size={group_size}")
        return w.reshape(-1, group_size)
    raise ValueError(f"granularity must be tensor|channel|group, got {granularity!r}")


def quant_params(x: torch.Tensor, bits: int, symmetric: bool):
    """Scale and zero point for each row of x (rows = quantization groups).

    symmetric : scale = max|x| / (2^(b-1) - 1),            zero = 0
    asymmetric: scale = (max(x,0) - min(x,0)) / (2^b - 1),  zero = round(-min(x,0) / scale)
    (the asymmetric range is widened to include 0 so that 0.0 is exactly representable, as GPTQ does)
    Returns scale, zero, qmin, qmax.
    """
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        qmin = -qmax
        scale = x.abs().amax(dim=1, keepdim=True) / qmax
        zero = torch.zeros_like(scale)
    else:
        qmin, qmax = 0, 2**bits - 1
        lo = x.amin(dim=1, keepdim=True).clamp(max=0)
        hi = x.amax(dim=1, keepdim=True).clamp(min=0)
        scale = (hi - lo) / qmax
        zero = torch.round(-lo / scale.clamp(min=1e-12))
    return scale.clamp(min=1e-12), zero, qmin, qmax  # clamp: an all-zero group must not divide by 0


def quantize(x, scale, zero, qmin, qmax):
    """q = clamp(round(x / scale) + zero, qmin, qmax)  -- the integers that would be stored."""
    return torch.clamp(torch.round(x / scale) + zero, qmin, qmax)


def dequantize(q, scale, zero):
    """x_hat = (q - zero) * scale  -- what the kernel reconstructs before (or while) multiplying."""
    return (q - zero) * scale


def fake_quant(w: torch.Tensor, bits: int = 4, symmetric: bool = True, granularity: str = "group",
               group_size: int = 128) -> torch.Tensor:
    """Round-to-nearest (RTN) quantize + dequantize. Returns a tensor with w's shape and dtype."""
    x = group_view(w.float(), granularity, group_size)
    s, z, qmin, qmax = quant_params(x, bits, symmetric)
    return dequantize(quantize(x, s, z, qmin, qmax), s, z).reshape(w.shape).to(w.dtype)


def error_stats(w: torch.Tensor, w_hat: torch.Tensor) -> dict:
    """MSE, relative Frobenius error ||w - w_hat|| / ||w||, max abs error and SQNR in dB."""
    w, w_hat = w.double(), w_hat.double()
    e = w - w_hat
    mse = e.pow(2).mean().item()
    sig = w.pow(2).mean().item()
    return {"mse": mse, "rel_err": (e.norm() / w.norm()).item(), "max_abs_err": e.abs().max().item(),
            "sqnr_db": 10 * math.log10(sig / mse) if mse > 0 else float("inf")}


def effective_bits(bits: int, granularity: str, shape, group_size: int = 128, symmetric: bool = True,
                   scale_bits: int = 16) -> float:
    """Bits per weight including metadata: one scale (scale_bits) per group, plus a `bits`-wide zero point
    per group when asymmetric (GPTQ packs its zeros at the weight bit width)."""
    n = shape[0] * shape[1]
    groups = {"tensor": 1, "channel": shape[0], "group": n // group_size}[granularity]
    return bits + groups * (scale_bits + (0 if symmetric else bits)) / n


def outlier_stats(w: torch.Tensor) -> dict:
    """Shape of the weight distribution: kurtosis (3 for a Gaussian), max|w|/std, share of |w| > 6 std."""
    x = w.double().flatten()
    mu, sd = x.mean(), x.std()
    z = (x - mu) / sd
    return {"std": sd.item(), "absmax": x.abs().max().item(), "absmax_over_std": (x.abs().max() / sd).item(),
            "kurtosis": z.pow(4).mean().item(), "frac_gt_6std": (z.abs() > 6).double().mean().item()}


# ======================================================================================================
# 5.2  Activation quantization, LLM.int8() decomposition, FP8
# ======================================================================================================


def fake_quant_act(x: torch.Tensor, bits: int = 8, mode: str = "per_token", static_scale=None) -> torch.Tensor:
    """Symmetric activation quantization of x (tokens, features).
    per_token : dynamic, one scale per token row computed at run time
    per_tensor: dynamic, one scale for the whole tensor computed at run time
    static    : a scale fixed in advance from calibration data (static_scale)"""
    qmax = 2 ** (bits - 1) - 1
    x = x.float()
    if mode == "per_token":
        s = x.abs().amax(dim=-1, keepdim=True) / qmax
    elif mode == "per_tensor":
        s = x.abs().amax() / qmax
    elif mode == "static":
        if static_scale is None:
            raise ValueError("mode='static' needs static_scale (run calibrate_scale first)")
        s = torch.as_tensor(static_scale, dtype=torch.float32, device=x.device)
    else:
        raise ValueError(mode)
    s = s.clamp(min=1e-12)
    return torch.clamp(torch.round(x / s), -qmax, qmax) * s


def calibrate_scale(samples: torch.Tensor, bits: int = 8, method: str = "minmax", percentile: float = 99.99):
    """Static (per-tensor) activation scale from calibration activations. 'percentile' clips rare outliers."""
    qmax = 2 ** (bits - 1) - 1
    a = samples.float().abs().flatten()
    if method == "minmax":
        return (a.max() / qmax).item()
    if method == "percentile":
        k = max(1, int(round(a.numel() * percentile / 100)))
        return (a.kthvalue(k).values / qmax).item()
    raise ValueError(method)


def int8_vectorwise_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Simulated W8A8: per-token scales for x, per-output-channel scales for w, int32-style accumulation
    (done in float64, exact for these magnitudes), then one rescale: y = (xq @ wq.T) * sx * sw.T"""
    sx = x.double().abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
    sw = w.double().abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
    xq = torch.round(x.double() / sx).clamp(-127, 127)
    wq = torch.round(w.double() / sw).clamp(-127, 127)
    return ((xq @ wq.T) * sx * sw.T).float()


def llm_int8_matmul(x: torch.Tensor, w: torch.Tensor, threshold: float = 6.0):
    """LLM.int8() mixed-precision decomposition (Dettmers et al. 2022): input feature columns where ANY token
    has |x| > threshold go through a 16-bit matmul; everything else through vector-wise int8.
    Returns (y, number_of_outlier_columns)."""
    cols = (x.abs() > threshold).any(dim=0)
    y = int8_vectorwise_matmul(x[:, ~cols], w[:, ~cols])
    if cols.any():
        y = y + (x[:, cols].half().float() @ w[:, cols].half().float().T)
    return y, int(cols.sum())


def fake_fp8(w: torch.Tensor, granularity: str = "channel", group_size: int = 128,
             fmt: torch.dtype = torch.float8_e4m3fn) -> torch.Tensor:
    """Scaled FP8: scale = absmax / finfo(fmt).max (448 for E4M3), cast to FP8, cast back, unscale."""
    fmax = torch.finfo(fmt).max
    x = group_view(w.float(), granularity, group_size)
    s = (x.abs().amax(dim=1, keepdim=True) / fmax).clamp(min=1e-12)
    return ((x / s).to(fmt).float() * s).reshape(w.shape).to(w.dtype)


# ======================================================================================================
# 5.3  GPTQ and AWQ on a single linear layer
# ======================================================================================================


def hessian(x: torch.Tensor) -> torch.Tensor:
    """H = 2/n * X^T X for calibration inputs X (n_tokens, in_features): the Hessian of ||XW^T - XW_q^T||^2
    with respect to each weight row. (The constant factor does not change GPTQ's result.)"""
    x = x.double().reshape(-1, x.shape[-1])
    return (2.0 / x.shape[0]) * (x.T @ x)


def layer_output_rel_err(w: torch.Tensor, w_hat: torch.Tensor, x: torch.Tensor) -> float:
    """||X W^T - X W_hat^T||_F / ||X W^T||_F -- the error that actually reaches the next layer."""
    x = x.double().reshape(-1, x.shape[-1])
    y = x @ w.double().T
    return ((x @ w_hat.double().T - y).norm() / y.norm()).item()


@torch.no_grad()
def gptq_quantize(w: torch.Tensor, h: torch.Tensor, bits: int = 4, group_size: int | None = 128,
                  symmetric: bool = False, damp: float = 0.01, act_order: bool = False) -> torch.Tensor:
    """Minimal GPTQ (Frantar et al. 2022), column by column. Returns the dequantized weight.

    For column i: quantize it, then spread its error over the not-yet-quantized columns j > i using the
    inverse Hessian:  W[:, j] -= (w_i - q_i) / Hinv[i, i] * Hinv[i, j].
    shortcut: no "lazy batch" blocking (same maths, worse memory traffic); fine for one layer, use
    GPTQModel / llm-compressor for whole models.
    """
    W = w.double().clone()
    H = h.double().clone()
    n = W.shape[1]
    dead = torch.diag(H) == 0                       # inputs that are always zero: weight irrelevant
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if act_order:                                    # quantize high-activation columns first
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    H += damp * torch.diag(H).mean() * torch.eye(n, dtype=H.dtype, device=H.device)
    # Upper Cholesky factor of H^-1: row i holds exactly the coefficients the update needs (see lesson 5.3)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    W, Hinv = W.float(), Hinv.float()                # factorise in fp64, sweep in fp32 (fp64 is slow on GPUs)
    Q = torch.zeros_like(W)
    gs = group_size or n
    for i in range(n):
        if i % gs == 0:                              # group params from the CURRENT (error-updated) weights
            s, z, qmin, qmax = quant_params(W[:, i:i + gs], bits, symmetric)
        q = dequantize(quantize(W[:, i:i + 1], s, z, qmin, qmax), s, z).squeeze(1)
        Q[:, i] = q
        err = (W[:, i] - q) / Hinv[i, i]
        W[:, i + 1:] -= err.unsqueeze(1) * Hinv[i, i + 1:].unsqueeze(0)
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q.to(w.dtype)


@torch.no_grad()
def awq_search(w: torch.Tensor, x: torch.Tensor, bits: int = 4, group_size: int = 128, grid: int = 20):
    """Core of AWQ (Lin et al. 2023): per-input-channel scales s = mean|x|^alpha protect salient channels.
    Quantize W*s, divide by s again (a real model folds 1/s into the previous op), pick the alpha that
    minimises the layer-output error. Returns (w_hat, best_alpha, errors_by_alpha)."""
    x = x.float().reshape(-1, x.shape[-1])
    wf = w.float()
    y = x @ wf.T
    act = x.abs().mean(dim=0)
    best, errs = None, {}
    for k in range(grid + 1):
        alpha = k / grid
        s = act.pow(alpha).clamp(min=1e-4)
        s = s / (s.max() * s.min()).sqrt()           # normalise so the scales straddle 1
        w_hat = fake_quant(wf * s, bits, False, "group", group_size) / s
        errs[alpha] = ((x @ w_hat.T - y).pow(2).mean() / y.pow(2).mean()).sqrt().item()
        if best is None or errs[alpha] < errs[best[1]]:
            best = (w_hat, alpha)
    return best[0].to(w.dtype), best[1], errs


# ======================================================================================================
# 5.4  NF4 (bitsandbytes / QLoRA) and HQQ
# ======================================================================================================


def nf4_codebook(offset: float = 0.9677083) -> torch.Tensor:
    """Rebuild NormalFloat4 the way bitsandbytes.functional.create_normal_map does: 8 positive and 7 negative
    quantiles of N(0,1) between probability `offset` and 0.5, plus an exact 0, normalised to [-1, 1]."""
    pos = torch.special.ndtri(torch.linspace(offset, 0.5, 9)[:-1].double())   # 8 values > 0
    neg = -torch.special.ndtri(torch.linspace(offset, 0.5, 8)[:-1].double())  # 7 values < 0
    v = torch.cat([pos, neg, torch.zeros(1, dtype=torch.float64)]).sort().values
    return (v / v.max()).float()


def codebook_quantize(w: torch.Tensor, code: torch.Tensor, blocksize: int = 64, chunk: int = 1 << 16):
    """Blockwise absmax + nearest-codebook-entry (NF4/FP4 style). Returns (uint8 indices, absmax per block)."""
    x = w.float().reshape(-1, blocksize)
    absmax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    code = code.to(x.device)
    idx = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    for i in range(0, x.shape[0], chunk):           # chunked: (blocks, 64, 16) distances can be large
        xn = x[i:i + chunk] / absmax[i:i + chunk]
        idx[i:i + chunk] = (xn.unsqueeze(-1) - code).abs().argmin(dim=-1).to(torch.uint8)
    return idx, absmax


def codebook_dequantize(idx, absmax, code, shape):
    return (code.to(absmax.device)[idx.long()] * absmax).reshape(shape)


def double_quant_absmax(absmax: torch.Tensor, blocksize: int = 256):
    """Second-level quantization of the per-block absmax values (QLoRA 'double quantization'):
    subtract the mean, then 8-bit per 256 constants with one fp32 scale each.
    shortcut: linear int8 here; bitsandbytes uses its 8-bit 'dynamic' float-like map. Same storage cost."""
    a = absmax.flatten().float()
    offset = a.mean()
    pad = (-a.numel()) % blocksize
    blocks = torch.nn.functional.pad(a - offset, (0, pad)).reshape(-1, blocksize)
    s = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    deq = (torch.round(blocks / s).clamp(-127, 127) * s).flatten()[: a.numel()] + offset
    return deq.reshape(absmax.shape)


def hqq_fake_quant(w: torch.Tensor, bits: int = 4, group_size: int = 64, iters: int = 20, lp: float = 0.7,
                   beta: float = 10.0, kappa: float = 1.01) -> torch.Tensor:
    """Half-Quadratic Quantization (Badri & Shaji 2023), calibration-free. Keeps min-max scales but optimises
    a FLOAT zero point to minimise the sparsity-promoting ||W - dequant(W)||_p^p (p<1) via alternating
    proximal steps, mirroring hqq.core.optimize.optimize_weights_proximal_legacy."""
    x = group_view(w.float(), "group", group_size)
    qmax = 2**bits - 1
    lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
    inv_s = qmax / (hi - lo).clamp(min=1e-8)        # HQQ stores 1/scale: W_q = round(W * inv_s + z)
    z = -lo * inv_s
    best_err, best_z = float("inf"), z
    for _ in range(iters):
        wq = torch.round(x * inv_s + z).clamp(0, qmax)
        wr = (wq - z) / inv_s
        e = x - wr
        we = torch.sign(e) * torch.relu(e.abs() - (1.0 / beta) * e.abs().pow(lp - 1))   # shrinkage operator
        z = torch.mean(wq - (x - we) * inv_s, dim=1, keepdim=True)
        beta *= kappa
        err = (x - wr).abs().mean().item()
        if err < best_err:
            best_err, best_z = err, z
        else:
            break
    wq = torch.round(x * inv_s + best_z).clamp(0, qmax)
    return ((wq - best_z) / inv_s).reshape(w.shape).to(w.dtype)


# ======================================================================================================
# 5.5  GGML block formats, byte-exact (see ggml/src/ggml-common.h)
# ======================================================================================================

QK = 32      # weights per block for Q4_0 / Q4_1 / Q5_0 / Q8_0
QK_K = 256   # weights per super-block for the K-quants


def _roundf(x: np.ndarray) -> np.ndarray:
    """C roundf(): halves round AWAY from zero (numpy's round goes to even)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def q8_0_encode(x: np.ndarray) -> np.ndarray:
    """block_q8_0 = { ggml_half d; int8_t qs[32]; } -> 34 bytes per 32 weights. d = max|x| / 127."""
    b = x.astype(np.float32).reshape(-1, QK)
    d = np.abs(b).max(axis=1, keepdims=True) / 127
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    qs = _roundf(b * inv).astype(np.int8)
    return np.concatenate([d.astype(np.float16).view(np.uint8), qs.view(np.uint8)], axis=1)


def q8_0_decode(raw: np.ndarray) -> np.ndarray:
    raw = raw.reshape(-1, 34)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    return (raw[:, 2:].copy().view(np.int8).astype(np.float32) * d).reshape(-1)


def q4_0_encode(x: np.ndarray) -> np.ndarray:
    """block_q4_0 = { ggml_half d; uint8_t qs[16]; } -> 18 bytes per 32 weights.
    d = (signed value with the largest magnitude) / -8, codes q = trunc(x/d + 8.5) clamped to 0..15,
    value = d * (q - 8). Byte j holds weight j in its low nibble and weight j+16 in its high nibble."""
    b = x.astype(np.float32).reshape(-1, QK)
    m = np.take_along_axis(b, np.abs(b).argmax(axis=1, keepdims=True), axis=1)
    d = m / -8
    inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
    q = np.clip(np.trunc(b * inv + np.float32(8.5)), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    return np.concatenate([d.astype(np.float16).view(np.uint8), packed], axis=1)


def q4_0_decode(raw: np.ndarray) -> np.ndarray:
    raw = raw.reshape(-1, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32)
    qs = raw[:, 2:]
    q = np.concatenate([qs & 0x0F, qs >> 4], axis=1).astype(np.float32) - 8
    return (q * d).reshape(-1)


def q4_k_scale_min(scales: np.ndarray, j: int):
    """get_scale_min_k4 from ggml: unpack the j-th (0..7) 6-bit sub-block scale and min from 12 bytes."""
    if j < 4:
        return scales[:, j] & 63, scales[:, j + 4] & 63
    sc = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
    mn = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc, mn


def q4_k_decode(raw: np.ndarray) -> np.ndarray:
    """block_q4_K = { ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qs[128]; } = 144 bytes / 256.
    8 sub-blocks of 32 weights; weight = d*sc_j * q - dmin*m_j, where sc_j, m_j are 6-bit integers.
    qs is consumed 32 bytes at a time: low nibbles -> sub-block 2k, high nibbles -> sub-block 2k+1."""
    raw = raw.reshape(-1, 144)
    d = raw[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
    dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
    scales, qs = raw[:, 4:16], raw[:, 16:]
    out = np.empty((raw.shape[0], QK_K), dtype=np.float32)
    for k in range(4):                               # four 64-weight chunks
        chunk = qs[:, 32 * k: 32 * (k + 1)]
        for half, nib in ((0, chunk & 0x0F), (1, chunk >> 4)):
            j = 2 * k + half
            sc, mn = q4_k_scale_min(scales, j)
            out[:, 32 * j: 32 * (j + 1)] = (d * sc)[:, None] * nib - (dmin * mn)[:, None]
    return out.reshape(-1)


# ======================================================================================================
# Evaluation helpers (used by lesson 5.1 and Project 2)
# ======================================================================================================

WIKITEXT = "wikitext-2-raw-test.txt"


def pick_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def eval_text_path() -> Path:
    """WikiText-2 (raw) test split as one text file in ~/llm-lab/data; downloaded once (~1.3 MB)."""
    from llmlab.paths import lab_home
    p = lab_home() / "data" / WIKITEXT
    if not p.exists():
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise SystemExit("pip install datasets  (needed once to download WikiText-2)") from e
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(ds["text"]), encoding="utf-8")
    return p


def eval_ids(tokenizer, n_tokens: int) -> torch.Tensor:
    ids = tokenizer(eval_text_path().read_text(encoding="utf-8"), return_tensors="pt").input_ids
    return ids[:, :n_tokens]


def windows(n: int, window: int = 512, stride: int = 256):
    """Yield (begin, end): windows of `window` tokens moving by `stride`; only the LAST `stride` tokens of
    each window are scored, so every scored token sees between window-stride and window-1 tokens of
    context (llama-perplexity's convention: score the second half of each 512-token chunk)."""
    for b in range(0, n - window + 1, stride):
        yield b, b + window


@torch.no_grad()
def window_logprobs(model, ids: torch.Tensor, b: int, e: int, stride: int) -> torch.Tensor:
    """float32 log-softmax over the vocabulary for the `stride` scored positions of window [b, e)."""
    dev = next(model.parameters()).device
    out = model(ids[:, b:e].to(dev), logits_to_keep=stride + 1)
    return torch.log_softmax(out.logits[0, :-1].float(), dim=-1)   # position t predicts token t+1


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, window: int = 512, stride: int = 256) -> dict:
    nll, n = 0.0, 0
    for b, e in windows(ids.shape[1], window, stride):
        lp = window_logprobs(model, ids, b, e, stride)
        tgt = ids[0, e - stride:e].to(lp.device)
        nll -= lp.gather(1, tgt[:, None]).sum().item()
        n += stride
    return {"ppl": math.exp(nll / n), "nll": nll / n, "scored_tokens": n}


@torch.no_grad()
def compare_to_baseline(model, base, ids: torch.Tensor, window: int = 512, stride: int = 256) -> dict:
    """Perplexity of both models plus mean KL(base || model) and top-1 agreement on the same positions."""
    nll_m = nll_b = kl = agree = 0.0
    n = 0
    for b, e in windows(ids.shape[1], window, stride):
        lm = window_logprobs(model, ids, b, e, stride)
        lb = window_logprobs(base, ids, b, e, stride).to(lm.device)
        tgt = ids[0, e - stride:e].to(lm.device)[:, None]
        nll_m -= lm.gather(1, tgt).sum().item()
        nll_b -= lb.gather(1, tgt).sum().item()
        kl += (lb.exp() * (lb - lm)).sum().item()
        agree += (lb.argmax(-1) == lm.argmax(-1)).sum().item()
        n += stride
    return {"ppl": math.exp(nll_m / n), "ppl_base": math.exp(nll_b / n), "kl_div": kl / n,
            "top1_agree": agree / n, "scored_tokens": n}
