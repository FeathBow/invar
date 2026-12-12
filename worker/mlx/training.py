from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn

from worker.mlx.numerics import inventory, qualified
from worker.mlx.temperature import tempered
from worker.roles import PROBABILITIES

LIBRARY = {"independent-native-rows/v9": (nn.QuantizedLinear, nn.QuantizedEmbedding)}


@contextmanager
def learning(profile, model):
    families = LIBRARY.get(profile.name)
    if families is None:
        yield
        return
    installed = dict(profile.families())
    modules = tuple((module, family, installed[family]) for family in families for module in inventory(model, family).values())
    if not modules or any(type(module) is not selected for module, _, selected in modules):
        raise TypeError("Native learning requires its declared inference projection inventory")
    try:
        for module, family, _ in modules:
            object.__setattr__(module, "__class__", family)
        yield
        if any(type(module) is not family for module, family, _ in modules):
            raise TypeError("Actual native learning projections changed inside their owned operation")
    finally:
        for module, _, selected in modules:
            object.__setattr__(module, "__class__", selected)


def description(profile):
    families = LIBRARY.get(profile.name)
    projection = {} if families is None else {
        "learning_projection": {"modules": [qualified(family) for family in families],
                                "schedule": "one complete logical trajectory per native projection",
                                "roles": ["objective_vjp", "reward_vjp"],
                                "lifetime": "owned numerical operation; inference classes restored before state observation"}}
    return {"probabilities": PROBABILITIES,
            **projection}


def logprobs(model, trajectory):
    return selected_logprobs(model(trajectory.tokens[:, :-1]), trajectory)


def selected_logprobs(logits, trajectory):
    tokens = trajectory.tokens
    response = tokens[:, trajectory.prompt_length:]
    logits = logits[:, trajectory.prompt_length - 1:, :].astype(mx.float32)
    distribution = tempered(logits - mx.logsumexp(logits, axis=-1, keepdims=True), trajectory.request.temperature)[0]
    return mx.log(mx.take_along_axis(distribution, response[:, :, None], axis=-1)).reshape(-1)
