import torch.nn as nn
import torch.nn.functional as F

from scripts.config import TransformerConfig
from .ffn import FFN as BaseFFN


class FFN(BaseFFN):
    def __init__(self, cfg: TransformerConfig):
        super().__init__(cfg)
        self.hidden_dim = cfg.hidden_dim
        self.ffn_dim = cfg.ffn_dim

        self.up = nn.Linear(self.hidden_dim, self.ffn_dim, bias=cfg.bias)
        self.down = nn.Linear(self.ffn_dim, self.hidden_dim, bias=cfg.bias)

    def forward(self, X):
        return self.down(F.gelu(self.up(X)))