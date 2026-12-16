"""Shared recurrent regressor used by lstm.py and gru.py."""
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CELLS = {"lstm": nn.LSTM, "gru": nn.GRU}


class RecurrentRegressor(nn.Module):
    def __init__(self, cell, in_dim, out_dim, hidden_size=256, num_layers=2,
                 bidirectional=True, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden_size), nn.GELU(), nn.Dropout(dropout))
        self.rnn = CELLS[cell](hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
                               bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        feat = hidden_size * (2 if bidirectional else 1)
        self.out = nn.Sequential(nn.LayerNorm(feat), nn.Linear(feat, out_dim))

    def forward(self, x, valid):
        """x [B,T,D], valid [B,T] bool (padding only at the end) -> [B,T,out_dim]"""
        T = x.shape[1]
        h = self.inp(x)
        lengths = valid.sum(1)
        if bool((lengths == T).all()):
            h, _ = self.rnn(h)
        else:  # packed so the backward direction starts at the last real frame
            packed = pack_padded_sequence(h, lengths.clamp_min(1).cpu(), batch_first=True,
                                          enforce_sorted=False)
            h, _ = self.rnn(packed)
            h, _ = pad_packed_sequence(h, batch_first=True, total_length=T)
        return self.out(h)
