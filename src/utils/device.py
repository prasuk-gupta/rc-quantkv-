"""Device / dtype selection and eager-attention model loading.

Why a helper instead of ``device_map="auto"``
---------------------------------------------
Every measurement in this project reads attention *probabilities*, which only
the eager attention path materialises (see ``src.models.llama_hook``). So the
loader must force ``attn_implementation="eager"`` and verify the instantiated
attention classes, not just the config flag.

Why the dtype depends on the device
-----------------------------------
* CUDA: bfloat16 where the GPU supports it (Ampere+), float16 otherwise -- the
  T4 the headline runs target has no bf16 kernels, and bf16 there silently
  falls back to slow emulation or errors.
* MPS: float16 (bf16 support is partial across macOS versions).
* CPU: float32. bf16 on CPU is slow and poorly covered, and float32 keeps the
  pilot numbers free of half-precision noise.
"""

from __future__ import annotations

import torch

_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def default_dtype_for(device: str) -> torch.dtype:
    """The dtype policy described in the module docstring."""
    if device.startswith("cuda"):
        # including_emulation=False: the default (True) reports bf16 as "supported"
        # on a T4 because the tensor can be created, even though no native kernels exist.
        try:
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # older torch without the argument
            native_bf16 = torch.cuda.is_bf16_supported()
        return torch.bfloat16 if native_bf16 else torch.float16
    if device.startswith("mps"):
        return torch.float16
    return torch.float32


def pick_device_and_dtype(prefer: str | None = None) -> tuple[str, torch.dtype]:
    """Resolve ``prefer`` (None/"auto"/"cuda"/"cuda:1"/"mps"/"cpu") to (device, dtype).

    An explicitly requested accelerator that is unavailable raises instead of
    silently falling back to CPU -- a GPU sweep that quietly ran on CPU would
    produce timing numbers that look valid and are not.
    """
    if prefer in (None, "", "auto"):
        if torch.cuda.is_available():
            device = "cuda"
        elif _mps_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = str(prefer)
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError(f"device {device!r} requested but CUDA is not available")
        if device.startswith("mps") and not _mps_available():
            raise ValueError(f"device {device!r} requested but MPS is not available")
        if not device.startswith(("cuda", "mps", "cpu")):
            raise ValueError(f"unsupported device {device!r}; expected auto, cuda[:i], mps or cpu")
    return device, default_dtype_for(device)


def resolve_dtype(name: str | torch.dtype | None, device: str) -> torch.dtype:
    """``None``/"auto" -> the device default; otherwise parse a dtype name."""
    if isinstance(name, torch.dtype):
        return name
    if name in (None, "", "auto"):
        return default_dtype_for(device)
    try:
        return _DTYPES[str(name).lower()]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}; expected auto or one of {sorted(_DTYPES)}") from None


def load_model_and_tokenizer(
    model_id: str,
    device: str | None = None,
    dtype: torch.dtype | str | None = None,
    device_map: str | dict | None = None,
    max_memory: dict | None = None,
    attn_implementation: str = "eager",
):
    """Load ``AutoModelForCausalLM`` plus a fast tokenizer.

    ``attn_implementation`` defaults to ``"eager"``, which every score-based
    policy needs on the full-matrix path and which is what every banked result
    was produced with. ``"sdpa"`` is for window-only scoring (item 4): it never
    materialises the attention matrix, which is the only way long contexts fit,
    but it also changes the KV cache and the hidden states, so rows produced
    under it are NOT comparable with eager rows and must go in their own
    results file. ``assert_eager_attention`` is only enforced for ``"eager"``.

    ``device``/``dtype`` default to :func:`pick_device_and_dtype`. Returns
    ``(model, tokenizer)``; the model is in eval mode with gradients disabled.

    ``device_map`` shards the model across GPUs via accelerate -- needed for
    Llama-3.1-8B in fp16 (~16 GB) on Kaggle's 2xT4 (2 x 15 GB), where a single
    card cannot hold it. With a device map, accelerate moves activations between
    cards, and the cache ends up holding each layer's tensors on that layer's own
    device, which the cache and hook code already handle (they never assume one
    device). Leave it None for a single GPU: ``.to(device)`` is faster.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.models.llama_hook import assert_eager_attention

    device, default = pick_device_and_dtype(device)
    dtype = default if dtype is None else resolve_dtype(dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError(f"{model_id}: a fast tokenizer is required for offset-based role alignment")
    if attn_implementation not in ("eager", "sdpa"):
        raise ValueError(f"attn_implementation must be 'eager' or 'sdpa', got {attn_implementation!r}")
    kwargs = dict(torch_dtype=dtype, attn_implementation=attn_implementation, low_cpu_mem_usage=True)
    if device_map is not None:
        if not device.startswith("cuda"):
            raise ValueError(f"device_map needs CUDA, got device={device!r}")
        kwargs["device_map"] = device_map
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device_map is None:
        model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if attn_implementation == "eager":
        assert_eager_attention(model)
    return model, tokenizer

def run_metadata(model_id: str, args, model) -> dict:
    """Provenance for a results file: what actually ran, not what was requested.

    ``--device``/``--dtype`` both default to "auto", and ``default_dtype_for``
    above resolves that per card: bf16 where the GPU supports it natively, fp16
    otherwise. One profile is therefore fp16 on a T4 and bf16 on an L4, and two
    runs of it can disagree row-for-row with nothing in the file to explain the
    difference -- exactly the ambiguity FINDING 7's environment caveat had to be
    left open about. Read dtype and device off a loaded parameter, and pin the
    library versions and the sliding-window flag down as well.

    Only affects rows written from now on; banked results are untouched.
    """
    import transformers

    param = next(model.parameters())
    meta = {
        "model": model_id,
        "profile": getattr(args, "profile", None),
        "dtype": str(param.dtype).replace("torch.", ""),
        "device": str(param.device),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "sliding_window_disabled": bool(getattr(args, "disable_sliding_window", False)),
        "device_map": getattr(args, "device_map", None),
        # Item 4. Read the backend off the CONSTRUCTED model, not off args: that
        # is what actually ran. SDPA and eager rows are not comparable, and
        # row_key carries neither, so this is the only thing in the file that
        # distinguishes them.
        "attn_backend": getattr(getattr(model, "config", None), "_attn_implementation", None),
        "score_mode": getattr(args, "score_mode", "full"),
    }
    if getattr(args, "score_mode", "full") == "window":
        from src.models.window_scorer import WINDOW_SCORER_CONTRACT

        meta["window_scorer"] = WINDOW_SCORER_CONTRACT
    if param.device.type == "cuda":
        try:
            meta["gpu"] = torch.cuda.get_device_name(param.device)
        except Exception:  # a name lookup must never kill a sweep
            pass
    return meta
