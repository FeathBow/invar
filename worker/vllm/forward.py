"""Forward-weight identity of the values the vLLM engine holds."""

from worker import forward

NAMES = (("language_model.model.", "model.language_model."), ("language_model.lm_head.", "lm_head."))
FIELDS = ("weight", "bias")
SHARDS = {"q": 0, "k": 1, "v": 2}


def checkpoint(name):
    stored = name.replace(".base_layer.", ".")
    for runtime, prefix in NAMES:
        if stored.startswith(runtime):
            return prefix + stored[len(runtime):]
    return None


def renamed(stored, part):
    module, _, field = stored.rpartition(".")
    return f"{module.rpartition('.')[0]}.{part}.{field}"


def stacking(model):
    return {(source, target, shard)
            for module in model.modules()
            for source, (target, shard) in getattr(getattr(module, "hf_to_vllm_mapper", None), "orig_to_new_stacked", {}).items()}


def widths(path, layer, parts, stacked):
    result = []
    for part in parts:
        shards = {shard for source, target, shard in stacked if source.endswith("." + part) and path.endswith(target)}
        if len(shards) != 1:
            raise ValueError(f"Fused parameter {path} does not declare one shard set for {part}")
        shard, = shards
        indices = shard if isinstance(shard, tuple) else (SHARDS.get(shard, shard),)
        result.append(sum(layer.output_sizes[index] for index in indices))
    return result


def dequantized(value, index):
    def produce():
        from bitsandbytes.functional import dequantize_4bit

        offsets = value.bnb_shard_offsets
        return dequantize_4bit(value[offsets[index]:offsets[index + 1]].view(-1, 1), value.bnb_quant_state[index])

    return produce


def tensors(path, layer, field, value, parts, stacked):
    stored = checkpoint(f"{path}.{field}")
    if stored is None:
        return []
    names = [stored] if parts is None else [renamed(stored, part) for part in parts]
    states = getattr(value, "bnb_quant_state", None)
    if states is not None:
        # The plugin quantizes each checkpoint tensor alone and keys its state by the packed position.
        if sorted(states) != list(range(len(names))):
            raise ValueError(f"Quantized parameter {stored} does not hold one state per checkpoint tensor")
        return [(name, dequantized(value, index)) for index, name in enumerate(names)]
    if parts is None:
        return [(stored, lambda: value)]
    sizes = widths(path.removesuffix(".base_layer"), layer, parts, stacked)
    if sum(sizes) != value.shape[0]:
        raise ValueError(f"Fused parameter {stored} does not match its declared shard widths")
    return [(name, lambda chunk=chunk: chunk) for name, chunk in zip(names, value.split(sizes), strict=True)]


def entries(model):
    packed = getattr(model, "packed_modules_mapping", None) or {}
    stacked = stacking(model)
    pairs = []
    for path, layer in model.named_modules(remove_duplicate=False):
        for field, value in layer.named_parameters(recurse=False):
            parts = packed.get(path.removesuffix(".base_layer").rpartition(".")[2]) if field in FIELDS else None
            pairs.extend(tensors(path, layer, field, value, parts, stacked))
    return forward.collect(pairs)


def identity(model):
    return forward.identity(entries(model))


def observed(worker, base, model):
    """Return the identity of ``model``, recomputed only when its base digest changes.

    The base digest covers every parameter, quantization state and buffer this
    identity reads, and the frozen weights do not change with the adapter.
    """
    cached = getattr(worker, "_invar_forward", None)
    if cached is None or cached[0] != base:
        cached = worker._invar_forward = (base, identity(model))
    return cached[1]
