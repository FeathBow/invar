"""Forward-weight identity of the values the vLLM engine holds."""

import torch

from worker import forward

CHECKPOINT_PREFIX = "model.language_model."
RUNTIME_PREFIX = "language_model.model."
FIELDS = ("weight", "bias")


def checkpoint(name):
    if name.startswith(RUNTIME_PREFIX):
        return CHECKPOINT_PREFIX + name[len(RUNTIME_PREFIX):]
    return name


def fused_parts(mapping, module):
    for key, parts in mapping.items():
        if module == key or module.endswith("." + key):
            return parts
    return None


def part_sizes(model, parts):
    config = getattr(model, "config", None)
    if config is None:
        config = getattr(getattr(model, "language_model", None), "config", None)
    text = getattr(config, "text_config", config)
    heads = getattr(text, "num_attention_heads", None)
    hidden = getattr(text, "hidden_size", None)
    if heads is None or hidden is None:
        return None
    width = getattr(text, "head_dim", None) or hidden // heads
    keys = getattr(text, "num_key_value_heads", None) or heads
    known = {"q_proj": heads * width, "k_proj": keys * width, "v_proj": keys * width}
    if set(parts) == {"q_proj", "k_proj", "v_proj"}:
        return [known[part] for part in parts]
    return None


def entries(model):
    mapping = getattr(model, "packed_modules_mapping", None) or {}
    result = {}
    for name, value in model.named_parameters(remove_duplicate=False):
        if "lora" in name.lower():
            continue
        module, _, field = name.rpartition(".")
        parts = fused_parts(mapping, module) if field in FIELDS else None
        if not parts:
            records = {checkpoint(name): value}
        else:
            sizes = part_sizes(model, parts)
            held = forward.dequantized(value)
            records = {checkpoint(chosen): item
                       for chosen, item in forward.split(name, held, parts, sizes=sizes).items()}
        for chosen, item in records.items():
            if chosen in result:
                raise ValueError(f"Forward-weight tensor {chosen} is reported twice")
            result[chosen] = item
    return result


def identity(model):
    return forward.identity(entries(model))
