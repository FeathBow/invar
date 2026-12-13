"""Forward-weight identity shared by the Hugging Face and vLLM workers.

The identity is computed over the values each worker holds, not over the
serialized layout it happens to use: checkpoint names and shapes, values
widened exactly to FP32, and no dtype tag.  A fused parameter is split into
its checkpoint tensors before this module sees it, and a quantized parameter
is dequantized first.  Adapters remain identified by their own digest.
"""

import hashlib
import json

import torch

FORMAT = b"invar-forward-values-v1\0"
CHUNK_BYTES = 4 * 1024 * 1024
METADATA_LENGTH_BYTES = 8
FLOATING = (torch.float16, torch.bfloat16, torch.float32)
QUANT_STATE_ATTRS = ("quant_state", "bnb_quant_state", "quantization_state")


def identity(entries):
    """Return the identity of ``entries``, a mapping of checkpoint name to value.

    Names and shapes are bound; values are compared as exact FP32 bits, so
    bf16 and FP32 storage of the same values give the same identity.  Values
    of any other dtype are refused rather than rounded silently.
    """
    if not isinstance(entries, dict):
        items = list(entries)
        names = [name for name, _ in items]
        if len(set(names)) != len(names):
            raise ValueError("Forward-weight names must be distinct")
        entries = dict(items)
    if not entries:
        raise ValueError("A forward-weight identity needs at least one tensor")
    result = hashlib.sha256(FORMAT)
    for name, value in sorted(entries.items()):
        if not isinstance(name, str) or not name:
            raise TypeError("A forward-weight name must be a nonempty string")
        selected = widen(dequantized(value))
        metadata = json.dumps([name, list(selected.shape)], separators=(",", ":")).encode()
        result.update(len(metadata).to_bytes(METADATA_LENGTH_BYTES, "big"))
        result.update(metadata)
        for block in blocks(selected):
            result.update(block)
    return result.hexdigest()


def split(name, value, parts, *, dim=0, sizes=None):
    """Split a fused parameter into checkpoint tensors named by ``parts``.

    ``parts`` holds the checkpoint component names in the fused order.  When
    ``sizes`` is absent the value splits evenly along ``dim``; otherwise the
    sizes name the length of every part.
    """
    if len(parts) < 2:
        raise ValueError("A fused parameter needs at least two checkpoint parts")
    if sizes is None:
        chunks = torch.chunk(value, len(parts), dim=dim)
        size = value.shape[dim]
        if size % len(parts) != 0 or any(chunk.shape[dim] * len(parts) != size for chunk in chunks):
            raise ValueError(f"Fused parameter {name} does not split evenly into {len(parts)} parts")
    else:
        if len(sizes) != len(parts) or sum(sizes) != value.shape[dim]:
            raise ValueError(f"Fused parameter {name} does not match its declared part sizes")
        chunks = torch.split(value, sizes, dim=dim)
    parent, _, field = name.rpartition(".")
    base = parent.rpartition(".")[0]
    return {f"{base}.{part}.{field}": chunk for part, chunk in zip(parts, chunks)}


def dequantized(value):
    state = next((getattr(value, name) for name in QUANT_STATE_ATTRS
                  if getattr(value, name, None) is not None), None)
    if state is None:
        return value
    import bitsandbytes.functional

    data = getattr(value, "data", value)
    if not isinstance(data, torch.Tensor):
        data = value
    return bitsandbytes.functional.dequantize_4bit(data, state)


def widen(value):
    if not isinstance(value, torch.Tensor):
        raise TypeError("A forward weight must be a tensor")
    if value.dtype not in FLOATING:
        raise TypeError(f"A forward weight must be floating point, not {value.dtype}")
    return value.detach()


def blocks(value):
    selected = widen(value)
    if selected.dtype != torch.float32:
        selected = selected.to(torch.float32)
    if selected.numel() == 0:
        return
    if selected.numel() * selected.element_size() <= CHUNK_BYTES:
        yield selected.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return
    axis = next((index for index, size in enumerate(selected.shape) if size > 1), None)
    if axis is None:
        yield selected.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return
    for part in selected.split(max(1, selected.shape[axis] // 2), dim=axis):
        yield from blocks(part)
