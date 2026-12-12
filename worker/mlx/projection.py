import mlx.core as mx
import mlx.nn as nn
from mlx_lm.tuner.lora import LoRALinear

BITS = 4
GROUP_SIZE = 64
MODE = "affine"
MINIMUM_COLUMNS = 2
PHYSICAL_ROWS = 4
SPLIT_ROWS = 64


def blocked(module, value):
    rows = value.reshape(-1, value.shape[-1])
    count = rows.shape[0]
    padding = -count % PHYSICAL_ROWS
    if padding:
        rows = mx.concatenate((rows, mx.zeros((padding, value.shape[-1]), dtype=rows.dtype)))
    result = mx.quantized_matmul(rows.reshape(-1, PHYSICAL_ROWS, value.shape[-1]), module.weight[None],
                                scales=module.scales[None], biases=module.biases[None],
                                transpose=True, group_size=GROUP_SIZE, bits=BITS, mode=MODE)
    return result.reshape(-1, module.weight.shape[0])[:count].reshape(*value.shape[:-1], module.weight.shape[0])


def stock(value):
    return value.size // value.shape[-1] >= SPLIT_ROWS


class RowLinear(nn.QuantizedLinear):
    def __call__(self, value):
        if stock(value):
            return super().__call__(value)
        result = blocked(self, value)
        return result + self.bias if "bias" in self else result


class RowEmbedding(nn.QuantizedEmbedding):
    def as_linear(self, value):
        return super().as_linear(value) if stock(value) else blocked(self, value)


class ColumnLoRALinear(LoRALinear):
    def __call__(self, value):
        base = self.linear(value)
        shape = value.shape
        columns = self.dropout(value).reshape(-1, shape[-1]).T
        count = columns.shape[-1]
        if count < MINIMUM_COLUMNS:
            columns = mx.repeat(columns, MINIMUM_COLUMNS, axis=-1)
        delta = self.lora_b.T @ (self.lora_a.T @ columns)
        delta = delta.T[:count].reshape(*shape[:-1], self.lora_b.shape[-1])
        return base + (self.scale * delta).astype(value.dtype)
