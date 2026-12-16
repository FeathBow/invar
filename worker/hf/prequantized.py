"""Pre-quantized CUDA base checkpoints shared by the HF and vLLM workers."""

import hashlib
import json
import os
from pathlib import Path

from worker import core
from worker.cohort import fields, identity as digest_identity

FORMAT = "invar-prequantized-base-v1"
MANIFEST = "prequantized.json"
PROCESSOR_FILES = ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json")
QUANTIZATION_FIELDS = ("load_in_4bit", "bnb_4bit_quant_type", "bnb_4bit_use_double_quant",
                       "bnb_4bit_compute_dtype", "bnb_4bit_quant_storage")
EXPECTED = (True, "nf4", True, "bfloat16", "uint8")


def expected():
    return dict(zip(QUANTIZATION_FIELDS, EXPECTED, strict=True))


def file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def files(directory):
    directory = Path(directory)
    return {str(path.relative_to(directory)): file_digest(path)
            for path in sorted(directory.rglob("*")) if path.is_file() and path != directory / MANIFEST}


def check_config(directory):
    configuration = core.decode((Path(directory) / "config.json").read_bytes())
    quantization = configuration.get("quantization_config")
    if not isinstance(quantization, dict) or quantization.get("quant_method") != "bitsandbytes":
        raise ValueError("Pre-quantized checkpoint does not declare bitsandbytes quantization")
    if any(quantization.get(name) != value for name, value in expected().items()):
        raise ValueError("Pre-quantized checkpoint has a different quantization recipe")


def check_source(directory):
    configuration = core.decode((Path(directory) / "config.json").read_bytes())
    if configuration.get("quantization_config") is not None:
        raise ValueError("The source checkpoint is already quantized")


def verify(directory, model, revision):
    directory = Path(directory)
    path = directory / MANIFEST
    raw = path.read_bytes()
    manifest = core.decode(raw)
    fields(manifest, "format model revision quantization files forward_weights tokenizer implementation numerical")
    if manifest["format"] != FORMAT:
        raise ValueError("Expected an Invar pre-quantized base manifest")
    if manifest["model"] != model or manifest["revision"] != revision:
        raise ValueError("Pre-quantized checkpoint belongs to another model or revision")
    if manifest["quantization"] != expected():
        raise ValueError("Pre-quantized checkpoint has a different quantization recipe")
    check_config(directory)
    recorded = manifest["files"]
    if not isinstance(recorded, dict) or recorded != files(directory):
        raise ValueError("Pre-quantized checkpoint files differ from its manifest")
    for name in recorded:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Pre-quantized checkpoint contains an unsafe file name")
    digest_identity(manifest["forward_weights"])
    digest_identity(manifest["tokenizer"])
    return manifest, hashlib.sha256(raw).hexdigest()


def write(directory, *, model, revision, forward_weights, tokenizer, implementation, numerical):
    directory = Path(directory)
    digest_identity(forward_weights)
    digest_identity(tokenizer)
    check_config(directory)
    manifest = {"format": FORMAT, "model": model, "revision": revision,
                "quantization": expected(), "files": files(directory),
                "forward_weights": forward_weights, "tokenizer": tokenizer,
                "implementation": implementation, "numerical": numerical}
    (directory / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return manifest


def environment():
    return {"vllm_batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT")}


def arguments(parser=None):
    import argparse

    parser = parser or argparse.ArgumentParser(description="Quantize a pinned CUDA base once for every Invar role")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        parser.error("--output must not already exist")
    return options


def quantize(options):
    import shutil

    import torch

    from worker.hf import backend
    from worker.hf import forward
    from worker.hf.metrics import measure, report
    from worker.hf.model import CPU_THREADS, DEFAULT_SEED, declared, load_base, snapshot
    from worker.hf.operation import digest as tokenizer_digest
    from worker.hf.operation import load as load_tokenizer
    from worker.implementation import LEARNING, current

    if not torch.cuda.is_available():
        raise RuntimeError("Pre-quantizing a CUDA base requires a CUDA device")
    torch.set_num_threads(CPU_THREADS)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    for name in ("allow_tf32", "allow_fp16_reduced_precision_reduction", "allow_bf16_reduced_precision_reduction"):
        setattr(torch.backends.cuda.matmul, name, False)
    torch.manual_seed(DEFAULT_SEED)
    torch.cuda.manual_seed_all(DEFAULT_SEED)

    identity = declared(options.config)
    if identity.checkpoint is not None:
        raise ValueError("The source declaration must name the bf16 model, not a pre-quantized checkpoint")
    source = snapshot(options.cache, identity)
    check_source(source)
    temporary = options.output.parent / (options.output.name + ".partial")
    if temporary.exists():
        raise ValueError(f"Temporary quantization directory already exists: {temporary}")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    temporary.mkdir()
    try:
        model, _ = measure("quantize", lambda: load_base(source, emit=report))
        model.eval()
        held = measure("forward_identity", lambda: forward.identity(model))
        tokenizer = load_tokenizer(source)
        tokenizer_id = tokenizer_digest(tokenizer)
        measure("save", lambda: model.save_pretrained(temporary, safe_serialization=True))
        tokenizer.save_pretrained(temporary)
        for name in PROCESSOR_FILES:
            source_file = Path(source) / name
            if source_file.is_file():
                shutil.copy2(source_file, temporary / name)
        numerical = {"backend": backend.description(), "environment": environment(),
                     "device": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability())}
        implementation = {"learning": current(LEARNING), "quantizer": file_digest(Path(__file__))}
        write(temporary, model=identity.model, revision=identity.revision,
              forward_weights=held, tokenizer=tokenizer_id,
              implementation=implementation, numerical=numerical)
        temporary.rename(options.output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {"stage": "prequantized", "format": FORMAT, "model": identity.model, "revision": identity.revision,
            "output": str(options.output), "forward_weights": held, "tokenizer": tokenizer_id,
            "manifest_sha256": file_digest(options.output / MANIFEST)}


def main():
    from worker.hf.metrics import report

    options = arguments()
    result = quantize(options)
    report(result.pop("stage"), result)
