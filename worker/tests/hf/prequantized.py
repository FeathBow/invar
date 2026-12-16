import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import torch
except ImportError as missing:
    raise unittest.SkipTest(f"{missing.name} is not installed") from missing

from worker.hf import forward, prequantized
from worker.hf.model import Declaration, declared, load_base
from worker.vllm import configuration as native


class PreQuantizedDeclarationTests(unittest.TestCase):
    def write(self, directory, value):
        path = Path(directory) / "declaration.json"
        path.write_text(json.dumps(value))
        return path

    def test_hugging_face_prequantized_declaration_resolves_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, {"format": "invar-hf-prequantized-model-v1",
                                          "model": "model", "revision": "a" * 40,
                                          "checkpoint": "base"})
            value = declared(path)
            self.assertEqual(value, Declaration("model", "a" * 40, str((Path(directory) / "base").resolve())))
            self.assertEqual(declared(self.write(directory, {"format": "invar-hf-model-v1",
                                                             "model": "model", "revision": "a" * 40})),
                             Declaration("model", "a" * 40))

    def test_vllm_prequantized_launches_resolve_the_checkpoint_without_hub_lookup(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            for selected, extra in ((native.PREQUANTIZED_FORMAT, {"handoff": "b" * 64}),
                                    (native.PREQUANTIZED_BASE_FORMAT, {}),
                                    (native.PREQUANTIZED_CHECKPOINT_FORMAT,
                                     {"handoff": "b" * 64, "template": "template"})):
                with self.subTest(format=selected):
                    path = self.write(directory, {"format": selected, "model": "model", "revision": "a" * 40,
                                                  "checkpoint": "base", "engine": {}, **extra})
                    value = native.read(path)
                    self.assertEqual(value.checkpoint, str((Path(directory) / "base").resolve()))
                    self.assertEqual(native.snapshot(value, "cache",
                                                     resolve=lambda *args, **kwargs: calls.append(args)),
                                     value.checkpoint)
            self.assertEqual(calls, [])

    def test_vllm_prequantized_checkpoint_keeps_its_adapter_template(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, {"format": native.PREQUANTIZED_CHECKPOINT_FORMAT,
                                          "model": "model", "revision": "a" * 40,
                                          "checkpoint": "base", "handoff": "b" * 64,
                                          "template": "template", "engine": {}})
            value = native.read(path)
            self.assertEqual(value.template, str((Path(directory) / "template").resolve()))
            self.assertEqual(value.handoff, "b" * 64)

    def test_vllm_prequantized_launch_requires_its_checkpoint(self):
        value = {"format": native.PREQUANTIZED_BASE_FORMAT, "model": "model",
                 "revision": "a" * 40, "engine": {}}
        with self.assertRaisesRegex(ValueError, "Expected exactly"):
            native.configuration(value)


class PreQuantizedRoundTripTests(unittest.TestCase):
    def test_hugging_face_reloads_the_saved_values_without_quantizing_again(self):
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig

        text = Qwen3_5TextConfig(vocab_size=32, hidden_size=64, intermediate_size=128,
                                 num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                 head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                                 linear_num_key_heads=4, linear_num_value_heads=4,
                                 max_position_embeddings=32)
        config = Qwen3_5Config(text_config=text, vocab_size=32, tie_word_embeddings=False)
        ignore = lambda *args, **kwargs: None
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "quantized"
            original = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16)
            original.requires_grad_(False)
            original.save_pretrained(source)
            before = forward.identity(original)
            model, _ = load_base(source, device="cpu", emit=ignore)
            held = forward.identity(model)
            self.assertNotEqual(before, held)
            model.save_pretrained(output)
            prequantized.write(output, model="model", revision="a" * 40,
                               forward_weights=held, tokenizer="d" * 64,
                               implementation={"worker": "e" * 64}, numerical={"tf32": False})
            prequantized.verify(output, "model", "a" * 40)
            with mock.patch("bitsandbytes.functional.quantize_4bit",
                            side_effect=AssertionError("pre-quantized weights were quantized again")):
                restored, _ = load_base(output, device="cpu", emit=ignore)
            self.assertEqual(held, forward.identity(restored))

    def test_quantizer_writes_a_complete_manifest_and_renames_the_output(self):
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
        from worker.tests.hf.tokenization import make_tokenizer

        text = Qwen3_5TextConfig(vocab_size=32, hidden_size=64, intermediate_size=128,
                                 num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                                 head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
                                 linear_num_key_heads=4, linear_num_value_heads=4,
                                 max_position_embeddings=32)
        config = Qwen3_5Config(text_config=text, vocab_size=32, tie_word_embeddings=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            output = root / "quantized"
            declaration = root / "model.json"
            Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(source)
            (source / "preprocessor_config.json").write_text(json.dumps({"image_processor_type": "fixture"}))
            declaration.write_text(json.dumps({"format": "invar-hf-model-v1", "model": "model",
                                               "revision": "a" * 40}))
            options = SimpleNamespace(cache=root / "cache", config=declaration, output=output)
            threads = torch.get_num_threads()
            precision = torch.get_float32_matmul_precision()
            cudnn = torch.backends.cudnn.allow_tf32
            matmul = {name: getattr(torch.backends.cuda.matmul, name) for name in
                      ("allow_tf32", "allow_fp16_reduced_precision_reduction",
                       "allow_bf16_reduced_precision_reduction")}
            try:
                with torch.random.fork_rng(devices=[]), \
                        mock.patch("torch.cuda.is_available", return_value=True), \
                        mock.patch("torch.cuda.manual_seed_all"), \
                        mock.patch("torch.cuda.get_device_name", return_value="cpu"), \
                        mock.patch("torch.cuda.get_device_capability", return_value=(0, 0)), \
                        mock.patch("worker.hf.metrics.measure", side_effect=lambda stage, operation, **kwargs: operation()), \
                        mock.patch("worker.hf.model.snapshot", return_value=source), \
                        mock.patch("worker.hf.model.load_base",
                                   side_effect=lambda path, emit: load_base(path, device="cpu", emit=emit)), \
                        mock.patch("worker.hf.operation.load", return_value=make_tokenizer()):
                    result = prequantized.quantize(options)
            finally:
                torch.set_num_threads(threads)
                torch.set_float32_matmul_precision(precision)
                torch.backends.cudnn.allow_tf32 = cudnn
                for name, value in matmul.items():
                    setattr(torch.backends.cuda.matmul, name, value)
            self.assertTrue(output.is_dir())
            self.assertTrue((output / "preprocessor_config.json").is_file())
            self.assertFalse((root / "quantized.partial").exists())
            self.assertEqual(result["forward_weights"], prequantized.verify(output, "model", "a" * 40)[0]["forward_weights"])
            self.assertEqual(len(result["manifest_sha256"]), 64)


class PreQuantizedManifestTests(unittest.TestCase):
    def build(self, directory):
        root = Path(directory)
        configuration = {"quantization_config": {"quant_method": "bitsandbytes", **prequantized.expected()}}
        (root / "config.json").write_text(json.dumps(configuration))
        (root / "model.safetensors").write_bytes(b"packed weights")
        (root / "tokenizer.json").write_text("{}")
        return prequantized.write(root, model="model", revision="a" * 40,
                                  forward_weights="c" * 64, tokenizer="d" * 64,
                                  implementation={"worker": "e" * 64}, numerical={"tf32": False})

    def test_manifest_binds_the_checkpoint_files_and_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            written = self.build(directory)
            manifest, digest = prequantized.verify(directory, "model", "a" * 40)
            self.assertEqual(manifest, written)
            self.assertEqual(len(digest), 64)
            self.assertEqual(set(manifest["files"]), {"config.json", "model.safetensors", "tokenizer.json"})

    def test_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.build(directory)
            (Path(directory) / "model.safetensors").write_bytes(b"other weights")
            with self.assertRaisesRegex(ValueError, "files differ"):
                prequantized.verify(directory, "model", "a" * 40)

    def test_another_model_or_recipe_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            self.build(directory)
            with self.assertRaisesRegex(ValueError, "another model"):
                prequantized.verify(directory, "other", "a" * 40)
            configuration = json.loads((Path(directory) / "config.json").read_text())
            configuration["quantization_config"]["bnb_4bit_quant_type"] = "fp4"
            (Path(directory) / "config.json").write_text(json.dumps(configuration))
            with self.assertRaisesRegex(ValueError, "different quantization recipe"):
                prequantized.verify(directory, "model", "a" * 40)

    def test_an_already_quantized_source_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            configuration = {"quantization_config": {"quant_method": "bitsandbytes"}}
            (Path(directory) / "config.json").write_text(json.dumps(configuration))
            with self.assertRaisesRegex(ValueError, "already quantized"):
                prequantized.check_source(directory)


if __name__ == "__main__":
    unittest.main()
