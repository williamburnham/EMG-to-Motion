"""Temporal CNN: stack of residual dilated 1-D convolution blocks (non-causal)."""
import torch.nn as nn


class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels of a [B, C, T] tensor (per frame, so padding never leaks in)."""

    def __init__(self, ch):
        super().__init__()
        self.norm = nn.LayerNorm(ch)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ResBlock(nn.Module):
    def __init__(self, ch, kernel_size, dilation, dropout):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.net = nn.Sequential(
            ChannelLayerNorm(ch),
            nn.Conv1d(ch, ch, kernel_size, padding=pad, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(ch, ch, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class TemporalCNN(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256, num_blocks=6, kernel_size=5,
                 dilation_growth=2, dilation_cycle=4, dropout=0.1):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd (keeps sequence length)"
        self.inp = nn.Conv1d(in_dim, hidden, 1)
        self.blocks = nn.Sequential(*[
            ResBlock(hidden, kernel_size, dilation_growth ** (i % dilation_cycle), dropout)
            for i in range(num_blocks)])
        self.out = nn.Sequential(ChannelLayerNorm(hidden), nn.Conv1d(hidden, out_dim, 1))

    def forward(self, x, valid):
        """x [B,T,D], valid [B,T] bool -> [B,T,out_dim]"""
        x = (x * valid[..., None]).transpose(1, 2)
        y = self.out(self.blocks(self.inp(x)))
        return y.transpose(1, 2)


def build(in_dim, out_dim, **cfg):
    return TemporalCNN(in_dim, out_dim, **cfg)
