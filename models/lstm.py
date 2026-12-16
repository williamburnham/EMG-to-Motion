"""LSTM regressor: per-frame input projection -> (bi)LSTM -> linear head."""
from ._rnn import RecurrentRegressor


def build(in_dim, out_dim, **cfg):
    return RecurrentRegressor("lstm", in_dim, out_dim, **cfg)
