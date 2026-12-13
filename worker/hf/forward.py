"""Forward-weight identity of the values a Hugging Face model holds."""

from worker import forward

PEFT_PREFIXES = ("base_model.model.",)


def checkpoint(name):
    for prefix in PEFT_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def entries(model):
    selected = {}
    for name, value in model.named_parameters(remove_duplicate=False):
        if value.requires_grad:
            continue
        selected[checkpoint(name)] = value
    return selected


def identity(model):
    return forward.identity(entries(model))
