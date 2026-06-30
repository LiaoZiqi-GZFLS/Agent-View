"""Convert a Florence-2 (OmniParser icon_caption) safetensors file to fp16.

The OmniParser v2 caption model ships as fp32 (~1GB). Casting its float
weights to fp16 halves the on-disk size (~540MB) with negligible captioning
quality loss — and the loader (``icon_caption.py``) already requests fp16 on
CUDA and upcasts to fp32 on CPU, so the fp16 file is a drop-in replacement.

Pure ``safetensors`` + ``numpy``; no torch, so this runs without the pinned
``requirements-caption.txt`` environment. Only ``float32`` tensors are cast —
integer buffers are copied verbatim and an already-fp16 file is a no-op.
"""
from typing import Dict, Tuple


def tensors_to_fp16(tensors: Dict[str, "object"]) -> Tuple[Dict[str, "object"], int, int]:
    """Cast every float32 array to float16, leaving other dtypes untouched.

    Returns ``(out, converted, kept)`` where ``converted`` counts float32
    tensors that were downcast and ``kept`` counts tensors left as-is (already
    half, or non-float buffers).
    """
    import numpy as np

    out: Dict[str, object] = {}
    converted = 0
    kept = 0
    for key, arr in tensors.items():
        if getattr(arr, "dtype", None) == np.float32:
            out[key] = arr.astype(np.float16)
            converted += 1
        else:
            out[key] = arr
            kept += 1
    return out, converted, kept


def convert_safetensors_to_fp16(in_path: str, out_path: str) -> Dict[str, int]:
    """Read ``in_path``, downcast float32 tensors to float16, write ``out_path``.

    Preserves the ``__metadata__`` header so the Hugging Face loader still
    recognizes the file. Returns a stats dict with ``converted``/``kept`` tensor
    counts and ``bytes_in``/``bytes_out`` file sizes.
    """
    import os

    from safetensors import safe_open
    from safetensors.numpy import save_file

    if not os.path.isfile(in_path):
        raise FileNotFoundError(f"safetensors file not found: {in_path}")

    tensors: Dict[str, object] = {}
    with safe_open(in_path, framework="numpy") as f:
        metadata = f.metadata()  # dict[str, str] | None
        for key in f.keys():
            tensors[key] = f.get_tensor(key)

    out, converted, kept = tensors_to_fp16(tensors)
    save_file(out, out_path, metadata=metadata)

    return {
        "converted": converted,
        "kept": kept,
        "bytes_in": os.path.getsize(in_path),
        "bytes_out": os.path.getsize(out_path),
    }
