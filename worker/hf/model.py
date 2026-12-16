from pathlib import Path
import re
from typing import NamedTuple

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

from worker import core
from worker.cohort import fields
from worker.hf import backend
from worker.hf import decoding
from worker.hf import forward
from worker.hf import prequantized
from worker import implementation
from worker.hf.metrics import report

FORMAT = "invar-hf-model-v1"
PREQUANTIZED_FORMAT = "invar-hf-prequantized-model-v1"
LORA_RANK = 8
LORA_ALPHA = 16
DEFAULT_SEED = 17
CPU_THREADS = 4


class Declaration(NamedTuple):
    model: str
    revision: str
    checkpoint: str | None = None


def declared(path):
    value = core.decode(Path(path).read_bytes())
    selected = value.get("format") if isinstance(value, dict) else None
    if selected == FORMAT:
        fields(value, "format model revision")
        checkpoint = None
    elif selected == PREQUANTIZED_FORMAT:
        fields(value, "format model revision checkpoint")
        checkpoint = value["checkpoint"]
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("A pre-quantized model declaration requires a checkpoint directory")
        checkpoint = str((Path(path).parent / checkpoint).resolve())
    else:
        raise ValueError("Expected a Hugging Face model declaration")
    if not isinstance(value["model"], str) or not value["model"]:
        raise ValueError("A model declaration requires a repository name")
    if not isinstance(value["revision"], str) or re.fullmatch(r"[0-9a-f]{40}", value["revision"]) is None:
        raise ValueError("A model declaration requires a pinned commit")
    return Declaration(value["model"], value["revision"], checkpoint)


def snapshot(cache, identity):
    if identity.checkpoint is not None:
        return Path(identity.checkpoint)
    from huggingface_hub import snapshot_download

    return snapshot_download(identity[0], revision=identity[1], cache_dir=cache, local_files_only=True)


def check_loading(loading, *, emit=report):
    diagnostic = dict(loading)
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        diagnostic[key] = sorted(loading[key])
    emit("loading", diagnostic)
    if any(loading.values()):
        raise RuntimeError("Checkpoint loading did not match the selected architecture")


def adapt(model):
    targets = [name for name, _ in model.named_modules()
               if name.startswith("model.language_model.layers.")
               and name.rsplit(".", 1)[-1] in {"gate_proj", "up_proj", "down_proj"}]
    if not targets:
        raise RuntimeError("No language-model adapter targets resolved")
    config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=targets,
                        lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    return get_peft_model(model, config), targets


def quantization():
    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_base(path, *, emit=report, device=0):
    selected = quantization()
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, device_map={"": device},
        quantization_config=selected, attn_implementation="eager",
        use_kernels=False, output_loading_info=True,
    )
    check_loading(loading, emit=emit)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, selected


def load_model(path, *, role, identity, emit=report, adapted=True):
    verified = None
    if identity.checkpoint is not None:
        _, verified = prequantized.verify(path, identity.model, identity.revision)
    model, selected = load_base(path, emit=emit)
    targets = []
    if adapted:
        model, targets = adapt(model)
    if any(p.requires_grad and p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("Adapter parameters do not match the FP32 training profile")
    model.gradient_checkpointing_disable()
    model.eval()
    emit("profile", {"model": identity[0], "revision": identity[1], "targets": targets,
                       "forward_weights": forward.identity(model),
                       "generation": decoding.description(),
                       "numerical": backend.description(), "implementation": implementation.current(role),
                       "quantization": selected.to_dict(),
                       "base_preparation": ("pre-quantized checkpoint; no quantization on load"
                                            if verified is not None else "freeze without bulk dtype promotion"),
                       **({"prequantized_base_sha256": verified} if verified is not None else {}),
                       "attention": "eager", "hub_kernels": False,
                       "gradient_checkpointing": model.is_gradient_checkpointing,
                       "lora_rank": LORA_RANK, "lora_alpha": LORA_ALPHA,
                       "parameters": {name: {"shape": list(p.shape), "dtype": str(p.dtype),
                                             "trainable": p.requires_grad}
                                      for name, p in model.named_parameters()}})
    return model


def adapter_state(model):
    if not isinstance(model, PeftModel):
        return {}
    return {name: value.detach().cpu().contiguous().clone()
            for name, value in get_peft_model_state_dict(model).items()}
