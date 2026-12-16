"""Transformer encoder regressor (non-causal self-attention over the window)."""
import math

import torch
import torch.nn as nn


class SinusoidalPE(nn.Module):
    def __init__(self, d_model, max_len=2048):
        super().__init__()
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class TransformerRegressor(nn.Module):
    def __init__(self, in_dim, out_dim, d_model=128, nhead=4, num_layers=4,
                 dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.pe = SinusoidalPE(d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, out_dim))

    def forward(self, x, valid):
        """x [B,T,D], valid [B,T] bool -> [B,T,out_dim]"""
        h = self.drop(self.pe(self.inp(x)))
        h = self.encoder(h, src_key_padding_mask=~valid)
        return self.out(h)


def build(in_dim, out_dim, **cfg):
    return TransformerRegressor(in_dim, out_dim, **cfg)
