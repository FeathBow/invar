import hashlib
import json
import types
import unittest
import weakref

try:
    import numpy
    import torch
    from bitsandbytes.functional import dequantize_4bit, quantize_4bit
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
except ImportError as missing:
    raise unittest.SkipTest(f"{missing.name} is not installed") from missing

from worker import forward
from worker.hf import forward as hf
from worker.hf.model import adapt
from worker.vllm import forward as vllm

LAYER = "model.language_model.layers.0."
PACKED = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"],
          "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"]}
STACKED = {".q_proj": (".qkv_proj", "q"), ".k_proj": (".qkv_proj", "k"), ".v_proj": (".qkv_proj", "v"),
           ".mlp.gate_proj": (".mlp.gate_up_proj", 0), ".mlp.up_proj": (".mlp.gate_up_proj", 1),
           ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)), ".in_proj_z": (".in_proj_qkvz", 3),
           ".in_proj_b": (".in_proj_ba", 0), ".in_proj_a": (".in_proj_ba", 1)}


def fixed(values):
    return {name: (lambda value=value: value) for name, value in values.items()}


def quantized(rows, seed):
    dense = torch.randn(rows, 64, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    return quantize_4bit(dense, blocksize=64, quant_type="nf4", compress_statistics=True)


def frozen(value, **attributes):
    parameter = torch.nn.Parameter(value, requires_grad=False)
    for key, item in attributes.items():
        setattr(parameter, key, item)
    return parameter


def place(root, name, parameter):
    module = root
    *path, field = name.split(".")
    for part in path:
        if not hasattr(module, part):
            module.add_module(part, torch.nn.Module())
        module = getattr(module, part)
    module.register_parameter(field, parameter)


class Linear(torch.nn.Module):
    def __init__(self, sizes, seed):
        super().__init__()
        self.output_sizes = sizes
        self.weight = frozen(torch.randn(sum(sizes), 64, generator=torch.Generator().manual_seed(seed)))


class Packed(torch.nn.Module):
    def __init__(self, shards):
        super().__init__()
        ends = torch.tensor([0] + [packed.shape[0] for packed, _ in shards]).cumsum(0)
        self.weight = frozen(torch.cat([packed for packed, _ in shards]),
                             bnb_quant_state={index: state for index, (_, state) in enumerate(shards)},
                             bnb_shard_offsets=ends)


class Wrapped(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.base_layer = layer


class ForwardIdentityTests(unittest.TestCase):
    def test_the_identity_hashes_names_shapes_and_fp32_values_across_blocks(self):
        values = torch.arange(forward.BLOCK + 3, dtype=torch.float32) / 7
        expected = hashlib.sha256(forward.FORMAT)
        metadata = json.dumps(["a", [forward.BLOCK + 3]], separators=(",", ":")).encode()
        expected.update(len(metadata).to_bytes(8, "big") + metadata + values.numpy().tobytes())
        self.assertEqual(forward.identity(fixed({"a": values})), expected.hexdigest())

    def test_bf16_and_fp32_storage_of_the_same_values_agree(self):
        values = torch.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=torch.float32)
        self.assertEqual(forward.identity(fixed({"a": values})), forward.identity(fixed({"a": values.to(torch.bfloat16)})))
        self.assertEqual(forward.identity(fixed({"a": values})), forward.identity(fixed({"a": values.to(torch.float16)})))

    def test_one_changed_value_changes_the_identity(self):
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
        changed = values.clone()
        changed[1, 0] += 1
        self.assertNotEqual(forward.identity(fixed({"a": values})), forward.identity(fixed({"a": changed})))

    def test_names_shapes_and_signed_zero_are_bound(self):
        values = torch.tensor([0.0], dtype=torch.float32)
        original = forward.identity(fixed({"a": values}))
        self.assertNotEqual(original, forward.identity(fixed({"b": values})))
        self.assertNotEqual(original, forward.identity(fixed({"a": values.reshape(1, 1)})))
        self.assertNotEqual(original, forward.identity(fixed({"a": -values})))
        with self.assertRaises(TypeError):
            forward.identity(fixed({"a": values.to(torch.float64)}))

    def test_an_empty_identity_and_a_repeated_name_are_refused(self):
        with self.assertRaises(ValueError):
            forward.identity({})
        with self.assertRaises(ValueError):
            forward.collect([("a", None), ("a", None)])

    def test_each_value_is_released_before_the_next_is_produced(self):
        produced = []

        def producer(offset):
            def produce():
                self.assertEqual([array for array in produced if array() is not None], [])
                array = numpy.arange(forward.BLOCK + 3, dtype=numpy.float32) + offset
                produced.append(weakref.ref(array))
                return torch.from_numpy(array)
            return produce

        forward.identity({f"w{offset}": producer(offset) for offset in range(3)})
        self.assertEqual(len(produced), 3)


class HuggingFaceForwardTests(unittest.TestCase):
    def test_language_model_names_are_the_same_with_and_without_the_adapter(self):
        with torch.device("meta"):
            model = Qwen3_5ForConditionalGeneration(Qwen3_5Config())
        model.requires_grad_(False)
        expected = {"model.language_model." + name
                    for name, _ in model.model.language_model.named_parameters(remove_duplicate=False)} | {"lm_head.weight"}
        self.assertEqual(set(hf.entries(model)), expected)
        adapted, _ = adapt(model)
        self.assertEqual(set(hf.entries(adapted)), expected)

    def test_a_quantized_base_weight_is_identified_by_its_dequantized_values(self):
        packed, state = quantized(4, 0)
        model = torch.nn.Module()
        place(model, "base_model.model." + LAYER + "mlp.down_proj.base_layer.weight", frozen(packed, quant_state=state))
        place(model, "base_model.model." + LAYER + "mlp.down_proj.lora_A.default.weight", torch.nn.Parameter(torch.ones(1, 64)))
        place(model, "base_model.model.model.visual.blocks.0.weight", frozen(torch.ones(1)))
        expected = forward.identity(fixed({LAYER + "mlp.down_proj.weight": dequantize_4bit(packed, state)}))
        self.assertEqual(hf.identity(model), expected)
        with torch.no_grad():
            packed[0, 0] ^= 0x0F
        self.assertNotEqual(hf.identity(model), expected)


class VllmForwardTests(unittest.TestCase):
    def build(self, stacked=STACKED):
        gate, up, down = quantized(3, 1), quantized(5, 2), quantized(2, 3)
        root = torch.nn.Module()
        root.packed_modules_mapping = PACKED
        root.visual = Linear([2], 4)
        root.language_model = torch.nn.Module()
        model = root.language_model.model = torch.nn.Module()
        model.hf_to_vllm_mapper = types.SimpleNamespace(orig_to_new_stacked=stacked)
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        layer.self_attn.qkv_proj = Wrapped(Linear([8, 2, 2], 5))
        layer.linear_attn = torch.nn.Module()
        layer.linear_attn.in_proj_qkvz = Linear([2, 2, 3, 3], 6)
        layer.linear_attn.in_proj_ba = Linear([1, 1], 7)
        layer.mlp = torch.nn.Module()
        layer.mlp.gate_up_proj = Wrapped(Packed([gate, up]))
        layer.mlp.down_proj = Wrapped(Packed([down]))
        model.layers = torch.nn.ModuleList([layer])
        model.embed_tokens = Linear([4], 8)
        root.language_model.lm_head = model.embed_tokens
        return root, layer, (gate, up, down)

    def test_the_vllm_layout_and_the_hugging_face_layout_of_the_same_values_agree(self):
        root, layer, (gate, up, down) = self.build()
        qkv = layer.self_attn.qkv_proj.base_layer.weight
        qkvz = layer.linear_attn.in_proj_qkvz.weight
        ba = layer.linear_attn.in_proj_ba.weight
        embed = root.language_model.model.embed_tokens.weight
        dense = {"self_attn.q_proj.weight": qkv[:8], "self_attn.k_proj.weight": qkv[8:10], "self_attn.v_proj.weight": qkv[10:],
                 "linear_attn.in_proj_qkv.weight": qkvz[:7], "linear_attn.in_proj_z.weight": qkvz[7:],
                 "linear_attn.in_proj_b.weight": ba[:1], "linear_attn.in_proj_a.weight": ba[1:]}
        reference = torch.nn.Module()
        for name, value in dense.items():
            place(reference, "base_model.model." + LAYER + name, frozen(value.detach().clone()))
        for name, (packed, state) in {"mlp.gate_proj": gate, "mlp.up_proj": up, "mlp.down_proj": down}.items():
            place(reference, "base_model.model." + LAYER + name + ".base_layer.weight", frozen(packed, quant_state=state))
        place(reference, "base_model.model.model.language_model.embed_tokens.weight", frozen(embed.detach().clone()))
        place(reference, "base_model.model.lm_head.weight", frozen(embed.detach().clone()))
        self.assertEqual(set(vllm.entries(root)), set(hf.entries(reference)))
        self.assertEqual(vllm.identity(root), hf.identity(reference))

    def test_a_fused_parameter_without_declared_shards_is_refused(self):
        root, _, _ = self.build({key: value for key, value in STACKED.items() if key != ".in_proj_z"})
        with self.assertRaises(ValueError):
            vllm.entries(root)

    def test_a_quantized_fused_parameter_needs_one_state_per_checkpoint_tensor(self):
        root, layer, (gate, _, _) = self.build()
        layer.mlp.gate_up_proj = Wrapped(Packed([gate]))
        with self.assertRaises(ValueError):
            vllm.entries(root)

    def test_the_identity_is_recomputed_only_when_the_base_digest_changes(self):
        root, _, _ = self.build()
        worker = types.SimpleNamespace()
        first = vllm.observed(worker, "base", root)
        with torch.no_grad():
            root.language_model.model.embed_tokens.weight.add_(1)
        self.assertEqual(vllm.observed(worker, "base", root), first)
        self.assertNotEqual(vllm.observed(worker, "changed", root), first)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
