"""Model registry. To add a model: create models/<name>.py exposing
`build(in_dim, out_dim, **settings) -> nn.Module` whose forward is `(x [B,T,D], valid [B,T]) -> [B,T,out]`,
add it to MODELS below, and add model_configs/<name>.json."""
from . import cnn, gru, lstm, transformer

MODELS = {"cnn": cnn, "lstm": lstm, "gru": gru, "transformer": transformer}


def build_model(name, in_dim, out_dim, settings):
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {sorted(MODELS)}")
    try:
        return MODELS[name].build(in_dim, out_dim, **settings)
    except TypeError as e:
        raise TypeError(f"Bad settings for model '{name}': {e}. "
                        f"See model_configs/{name}.json and models/{name}.py") from e


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

