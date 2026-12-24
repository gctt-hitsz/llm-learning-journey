import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg

    def forward(self, x, mask=None):
        raise NotImplementedError