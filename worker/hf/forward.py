"""Forward-weight identity of the values a Hugging Face model holds."""

from worker import forward

PEFT = "base_model.model."
LANGUAGE = ("model.language_model.", "lm_head.")


def checkpoint(name):
    stored = name.removeprefix(PEFT).replace(".base_layer.", ".")
    return stored if stored.startswith(LANGUAGE) else None


def produced(value):
    state = getattr(value, "quant_state", None)
    if state is None:
        return lambda: value

    def dequantized():
        from bitsandbytes.functional import dequantize_4bit

        return dequantize_4bit(value.data, state)

    return dequantized


def entries(model):
    return forward.collect((stored, produced(value)) for name, value in model.named_parameters(remove_duplicate=False)
                           if not value.requires_grad and (stored := checkpoint(name)) is not None)


def identity(model):
    return forward.identity(entries(model))
