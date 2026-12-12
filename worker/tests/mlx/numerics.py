import unittest

try:
    import mlx  # noqa: F401
except ImportError as missing:
    raise unittest.SkipTest(f"{missing.name} is not installed") from missing

import json
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tuner.lora import LoRALinear

from worker.mlx import adapter as mlx_adapter
from worker.mlx import model as mlx_model
from worker.mlx import numerics as mlx_numerics
from worker.mlx.projection import SPLIT_ROWS, ColumnLoRALinear, RowEmbedding, RowLinear
from worker.mlx import rollout as mlx_rollout
from worker.mlx import tensors as mlx_tensors
from worker.tests.mlx.rollout import model
from worker.mlx import training as mlx_training

INPUT_WIDTH = 5120
OUTPUT_WIDTH = 48
ROW_COUNT = SPLIT_ROWS - 1
ROW_COUNTS = (1, 2, 3, 4, 5, 7, 8, 9, 13, 31, 32, 33, ROW_COUNT)
STOCK_ROWS = (SPLIT_ROWS, SPLIT_ROWS + 3, 134)
PARAMETER_SCALE = 0.01


def projection():
    linear = nn.Linear(INPUT_WIDTH, OUTPUT_WIDTH, bias=False)
    linear.set_dtype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4)


def embedding():
    table = nn.Embedding(OUTPUT_WIDTH, INPUT_WIDTH)
    table.set_dtype(mx.bfloat16)
    return nn.QuantizedEmbedding.from_embedding(table, group_size=64, bits=4)


class NumericsTests(unittest.TestCase):
    def rows(self, operation, inputs):
        expected = operation(inputs)
        mx.eval(expected)
        for count in ROW_COUNTS:
            with self.subTest(rows=count):
                self.assertTrue(mlx_tensors.equal({"output": operation(inputs[:count])}, {"output": expected[:count]}))
        self.assertTrue(mlx_tensors.equal({"output": operation(inputs[::-1])[::-1]}, {"output": expected}))
        middle = ROW_COUNT // 2
        split = mx.concatenate((operation(inputs[:middle]), operation(inputs[middle:])))
        self.assertTrue(mlx_tensors.equal({"output": split}, {"output": expected}))

    def test_nonzero_quantized_and_lora_projections_preserve_physical_rows(self):
        mx.random.seed(71)
        inputs = mx.random.normal((ROW_COUNT, INPUT_WIDTH)).astype(mx.bfloat16)
        linear = projection()
        object.__setattr__(linear, "__class__", RowLinear)
        self.rows(linear, inputs)
        adapter = LoRALinear.from_base(linear, r=mlx_adapter.RANK, scale=mlx_adapter.SCALE)
        adapter.lora_b = mx.random.normal(adapter.lora_b.shape) * PARAMETER_SCALE
        object.__setattr__(adapter, "__class__", ColumnLoRALinear)
        self.rows(adapter, inputs)

    def test_tied_projection_preserves_physical_rows(self):
        mx.random.seed(67)
        inputs = mx.random.normal((ROW_COUNT, INPUT_WIDTH)).astype(mx.bfloat16)
        tied = embedding()
        object.__setattr__(tied, "__class__", RowEmbedding)
        self.rows(tied.as_linear, inputs)

    def test_calls_of_stock_rows_use_the_library_projection(self):
        mx.random.seed(79)
        inputs = mx.random.normal((max(STOCK_ROWS), INPUT_WIDTH)).astype(mx.bfloat16)
        linear = projection()
        object.__setattr__(linear, "__class__", RowLinear)
        tied = embedding()
        object.__setattr__(tied, "__class__", RowEmbedding)
        for count in STOCK_ROWS:
            with self.subTest(rows=count):
                self.assertTrue(mlx_tensors.equal({"output": linear(inputs[:count])},
                                                  {"output": nn.QuantizedLinear.__call__(linear, inputs[:count])}))
                self.assertTrue(mlx_tensors.equal({"output": tied.as_linear(inputs[:count])},
                                                  {"output": nn.QuantizedEmbedding.as_linear(tied, inputs[:count])}))

    def test_row_independent_generation_prefills_one_request_below_stock_rows(self):
        primary, _ = model()
        mlx_numerics.PRIMARY.install(primary)
        self.assertEqual(mlx_rollout.prefill_batch_size(primary, mlx_rollout.Sampling(batch_size=4, prefill_step=2)), 1)
        with self.assertRaisesRegex(ValueError, "decode batch below"):
            mlx_rollout.prefill_batch_size(primary, mlx_rollout.Sampling(batch_size=SPLIT_ROWS, prefill_step=2))
        ordinary, _ = model()
        mlx_numerics.NATIVE.install(ordinary)
        self.assertEqual(mlx_rollout.prefill_batch_size(ordinary, mlx_rollout.Sampling(batch_size=4, prefill_step=2)), 4)

    def test_runtime_configuration_selects_the_profile(self):
        path = Path(tempfile.mkdtemp(prefix="invar-mlx-numerics-")) / "config.json"
        declared = {"format": "invar-mlx-runtime-v1", "batch_size": 1, "prefill_step": 16, "cache_bytes": 0}
        for extra, expected in (({}, mlx_numerics.PRIMARY), ({"numerics": "primary"}, mlx_numerics.PRIMARY),
                                ({"numerics": "native"}, mlx_numerics.NATIVE)):
            path.write_text(json.dumps({**declared, **extra}))
            self.assertIs(mlx_model.configuration(path).profile(), expected)
        for invalid in ("stock", ["native"], None):
            path.write_text(json.dumps({**declared, "numerics": invalid}))
            with self.assertRaisesRegex(ValueError, "primary or native"):
                mlx_model.configuration(path)

    def test_stock_profile_observation_carries_no_row_independent_fields(self):
        ordinary, _ = model()
        mlx_numerics.NATIVE.install(ordinary)
        observed = mlx_numerics.NATIVE.observe(ordinary)
        self.assertFalse({"projection_stock_rows", "prefill", "attention_stock_queries"} & set(observed))
        primary, _ = model()
        mlx_numerics.PRIMARY.install(primary)
        self.assertEqual({key: mlx_numerics.PRIMARY.observe(primary)[key] for key in ("projection_stock_rows", "attention_stock_queries")},
                         {"projection_stock_rows": SPLIT_ROWS, "attention_stock_queries": 64})

    def test_installation_refuses_an_embedding_of_another_representation(self):
        primary, config = model()
        language = primary.language_model.model
        table = nn.Embedding(config["vocab_size"], config["hidden_size"])
        table.set_dtype(mx.bfloat16)
        language.embed_tokens = nn.QuantizedEmbedding.from_embedding(table, group_size=64, bits=8)
        with self.assertRaisesRegex(ValueError, "affine4/group64"):
            mlx_numerics.PRIMARY.install(primary)
        self.assertIs(type(language.embed_tokens), nn.QuantizedEmbedding)
        self.assertIs(type(primary.layers[0].linear_attn.in_proj_a), nn.QuantizedLinear)

    def test_actual_arithmetic_is_required_by_its_assembly_binding(self):
        mx.random.seed(73)
        primary, config = model()
        mlx_numerics.PRIMARY.install(primary)
        numerical = mlx_numerics.PRIMARY.observe(primary)
        first = mlx_adapter.images(primary, config, numerics=numerical)
        with self.assertRaisesRegex(TypeError, "Actual native arithmetic"):
            mlx_numerics.NATIVE.observe(primary)
        tied = primary.language_model.model.embed_tokens
        object.__setattr__(tied, "__class__", nn.QuantizedEmbedding)
        with self.assertRaisesRegex(TypeError, "Actual native arithmetic"):
            mlx_numerics.PRIMARY.observe(primary)
        object.__setattr__(tied, "__class__", RowEmbedding)
        module = primary.layers[0].linear_attn.in_proj_a
        object.__setattr__(module, "__class__", nn.QuantizedLinear)
        with self.assertRaisesRegex(TypeError, "Actual native arithmetic"):
            mlx_numerics.PRIMARY.observe(primary)
        mx.random.seed(73)
        ordinary, config = model()
        mlx_numerics.NATIVE.install(ordinary)
        second = mlx_adapter.images(ordinary, config, numerics=mlx_numerics.NATIVE.observe(ordinary))
        self.assertEqual(first["base"], second["base"])
        self.assertNotEqual(first["assembly"], second["assembly"])
        self.assertTrue(mlx_tensors.equal(mlx_adapter.state(primary), mlx_adapter.state(ordinary)))

    def test_learning_projection_scope_restores_the_actual_inference_arithmetic(self):
        mx.random.seed(71)
        inputs = mx.random.normal((ROW_COUNT, INPUT_WIDTH)).astype(mx.bfloat16)
        model = nn.Sequential(projection(), embedding())
        linear, tied = model.layers
        object.__setattr__(linear, "__class__", RowLinear)
        object.__setattr__(tied, "__class__", RowEmbedding)

        def outputs():
            return {"linear": linear(inputs), "tied": tied.as_linear(inputs)}

        before = outputs()
        native = {"linear": nn.QuantizedLinear.__call__(linear, inputs), "tied": nn.QuantizedEmbedding.as_linear(tied, inputs)}
        mx.eval(before, native)
        for name in before:
            self.assertFalse(mlx_tensors.equal({name: before[name]}, {name: native[name]}))
        with mlx_training.learning(mlx_numerics.PRIMARY, model):
            self.assertTrue(mlx_tensors.equal(outputs(), native))
        self.assertTrue(mlx_tensors.equal(outputs(), before))
        with self.assertRaisesRegex(ArithmeticError, "unfinished numerical operation"):
            with mlx_training.learning(mlx_numerics.PRIMARY, model):
                mx.eval(outputs())
                raise ArithmeticError("unfinished numerical operation")
        self.assertTrue(mlx_tensors.equal(outputs(), before))


if __name__ == "__main__":
    unittest.main()
