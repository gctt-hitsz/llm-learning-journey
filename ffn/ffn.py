import torch.nn as nn


class FFN(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg

    def forward(self, x):
        raise NotImplementedError