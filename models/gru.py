"""GRU regressor: per-frame input projection -> (bi)GRU -> linear head."""
from ._rnn import RecurrentRegressor


def build(in_dim, out_dim, **cfg):
    return RecurrentRegressor("gru", in_dim, out_dim, **cfg)
