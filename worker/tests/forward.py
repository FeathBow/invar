import sys
import types
import unittest
from unittest import mock

try:
    import torch
except ImportError as missing:
    raise unittest.SkipTest(f"{missing.name} is not installed") from missing

from worker import forward
from worker.hf import forward as hf
from worker.vllm import forward as vllm

GATE = "model.language_model.layers.0.mlp.gate_proj.weight"
UP = "model.language_model.layers.0.mlp.up_proj.weight"
FUSED = "model.language_model.layers.0.mlp.gate_up_proj.weight"


class ForwardIdentityTests(unittest.TestCase):
    def test_fused_and_unfused_layouts_of_the_same_values_agree(self):
        gate = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        up = torch.tensor([[-1.0, 0.5], [7.0, -8.0]], dtype=torch.float32)
        unfused = forward.identity({GATE: gate, UP: up})
        fused = forward.identity(forward.split(FUSED, torch.cat([gate, up], dim=0), ["gate_proj", "up_proj"]))
        self.assertEqual(unfused, fused)
        uneven = forward.split(FUSED, torch.cat([gate, up[:1]], dim=0), ["gate_proj", "up_proj"], sizes=[2, 1])
        self.assertEqual(forward.identity({GATE: gate, UP: up[:1]}), forward.identity(uneven))

    def test_bf16_and_fp32_storage_of_the_same_values_agree(self):
        values = torch.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=torch.float32)
        self.assertEqual(forward.identity({"a": values}), forward.identity({"a": values.to(torch.bfloat16)}))
        self.assertEqual(forward.identity({"a": values}), forward.identity({"a": values.to(torch.float16)}))

    def test_one_changed_value_changes_the_identity(self):
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        original = forward.identity({"a": values})
        changed = values.clone()
        changed[1, 0] += 1
        self.assertNotEqual(original, forward.identity({"a": changed}))

    def test_names_shapes_and_signed_zero_are_bound(self):
        values = torch.tensor([0.0], dtype=torch.float32)
        original = forward.identity({"a": values})
        self.assertNotEqual(original, forward.identity({"b": values}))
        self.assertNotEqual(original, forward.identity({"a": values.reshape(1, 1)}))
        self.assertNotEqual(original, forward.identity({"a": -values}))
        with self.assertRaises(TypeError):
            forward.identity({"a": values.to(torch.float64)})

    def test_an_empty_identity_is_refused(self):
        with self.assertRaises(ValueError):
            forward.identity({})

    def test_a_quantized_parameter_is_identified_by_the_values_it_holds(self):
        held = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        fake = types.ModuleType("bitsandbytes")
        functional = types.ModuleType("bitsandbytes.functional")
        functional.dequantize_4bit = lambda data, state: state
        fake.functional = functional

        class Quantized:
            def __init__(self, state):
                self.data = torch.zeros(1, dtype=torch.uint8)
                self.quant_state = state

        with mock.patch.dict(sys.modules, {"bitsandbytes": fake, "bitsandbytes.functional": functional}):
            self.assertEqual(forward.identity({"a": Quantized(held)}), forward.identity({"a": held}))
            self.assertNotEqual(forward.identity({"a": Quantized(held)}), forward.identity({"a": held + 1}))


class HuggingFaceForwardTests(unittest.TestCase):
    def test_trainable_adapter_is_excluded_and_changing_it_does_not_change_the_base(self):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.language_model = torch.nn.Linear(2, 2, bias=False)
        model.adapter = torch.nn.Parameter(torch.ones(1))
        model.model.language_model.weight.requires_grad_(False)
        with torch.no_grad():
            model.model.language_model.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        original = hf.identity(model)
        with torch.no_grad():
            model.adapter.add_(1)
        self.assertEqual(original, hf.identity(model))
        with torch.no_grad():
            model.model.language_model.weight.neg_()
        self.assertNotEqual(original, hf.identity(model))

    def test_peft_prefix_is_removed_and_dtype_is_not_bound(self):
        wrapped = torch.nn.Module()
        wrapped.base_model = torch.nn.Module()
        wrapped.base_model.model = torch.nn.Linear(2, 2, bias=False)
        bare = torch.nn.Linear(2, 2, bias=False)
        weight = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        for model in (wrapped.base_model.model, bare):
            model.weight.requires_grad_(False)
            with torch.no_grad():
                model.weight.copy_(weight)
        self.assertEqual(hf.identity(wrapped), hf.identity(bare))
        self.assertEqual(hf.checkpoint("base_model.model.model.language_model.weight"), "model.language_model.weight")
        bare.to(torch.bfloat16)
        self.assertEqual(hf.identity(wrapped), hf.identity(bare))


class VllmForwardTests(unittest.TestCase):
    def build(self):
        engine = torch.nn.Module()
        engine.language_model = torch.nn.Module()
        engine.language_model.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_up_proj = torch.nn.Linear(2, 4, bias=False)
        engine.language_model.model.layers = torch.nn.ModuleList([layer])
        engine.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
        return engine, layer.mlp.gate_up_proj.weight

    def test_fused_runtime_parameter_is_mapped_to_checkpoint_names_and_split(self):
        engine, weight = self.build()
        gate = weight[:2].detach().clone()
        up = weight[2:].detach().clone()
        expected = forward.identity({"model.language_model.layers.0.mlp.gate_proj.weight": gate,
                                     "model.language_model.layers.0.mlp.up_proj.weight": up})
        self.assertEqual(vllm.identity(engine), expected)

    def test_qkv_parts_use_the_configured_head_widths(self):
        engine = torch.nn.Module()
        engine.config = types.SimpleNamespace(num_attention_heads=4, num_key_value_heads=2, hidden_size=8)
        engine.language_model = torch.nn.Module()
        engine.language_model.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.qkv_proj = torch.nn.Linear(2, 16, bias=False)
        engine.language_model.model.layers = torch.nn.ModuleList([layer])
        engine.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        weight = layer.self_attn.qkv_proj.weight
        expected = forward.identity({
            "model.language_model.layers.0.self_attn.q_proj.weight": weight[:8],
            "model.language_model.layers.0.self_attn.k_proj.weight": weight[8:12],
            "model.language_model.layers.0.self_attn.v_proj.weight": weight[12:],
        })
        self.assertEqual(vllm.identity(engine), expected)

    def test_unfused_parameter_keeps_its_checkpoint_name(self):
        engine = torch.nn.Module()
        engine.language_model = torch.nn.Module()
        engine.language_model.model = torch.nn.Module()
        engine.language_model.model.embed_tokens = torch.nn.Embedding(2, 2)
        expected = forward.identity({"model.language_model.embed_tokens.weight":
                                     engine.language_model.model.embed_tokens.weight})
        self.assertEqual(vllm.identity(engine), expected)
        self.assertEqual(vllm.checkpoint("language_model.model.layers.0.mlp.gate_proj.weight"), GATE)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
