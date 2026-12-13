"""Forward-weight identity shared by the Hugging Face and vLLM workers.

The identity is computed over the values each worker holds, not over the
layout it happens to use: checkpoint names and shapes, values widened exactly
to FP32, and no dtype tag.  Each worker maps its own layout to checkpoint
tensors first, and the trainable adapter keeps its own digest.
"""

import hashlib
import json

import torch

FORMAT = b"invar-forward-values-v1\0"
BLOCK = 1 << 20
FLOATING = (torch.float16, torch.bfloat16, torch.float32)


def collect(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Forward-weight tensor {name} is reported twice")
        result[name] = value
    return result


def absorb(result, name, value):
    if value.dtype not in FLOATING:
        raise TypeError(f"Forward weight {name} must be floating point, not {value.dtype}")
    metadata = json.dumps([name, list(value.shape)], separators=(",", ":")).encode()
    result.update(len(metadata).to_bytes(8, "big"))
    result.update(metadata)
    flat = value.reshape(-1)
    for start in range(0, flat.numel(), BLOCK):
        result.update(flat[start:start + BLOCK].cpu().to(torch.float32).numpy().tobytes())


def identity(entries):
    """Return the identity of ``entries``, checkpoint names mapped to functions producing their values.

    Each value is produced only after the previous one is released, so a worker
    holds one dequantized tensor at once, and each is widened to FP32 on the
    host one block at a time.
    """
    if not entries:
        raise ValueError("A forward-weight identity needs at least one tensor")
    result = hashlib.sha256(FORMAT)
    for name, produce in sorted(entries.items()):
        absorb(result, name, produce().detach())
    return result.hexdigest()
