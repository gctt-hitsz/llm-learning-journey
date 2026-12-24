import math
import torch.nn as nn
import torch.nn.functional as F
from scripts.config import TransformerConfig
from .attention import Attention as BaseAttention


class Attention(BaseAttention):
    def __init__(self, cfg: TransformerConfig):
        super().__init__(cfg)
        self.hidden_dim = cfg.hidden_dim
        self.num_head = cfg.num_head
        self.head_dim = self.hidden_dim // self.num_head
        assert self.head_dim * self.num_head == self.hidden_dim

        self.q_proj = nn.Linear(self.hidden_dim, self.num_head * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(self.hidden_dim, self.num_head * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(self.hidden_dim, self.num_head * self.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=cfg.bias)


    def forward(self, X, mask=None):
        batch_size, seq_len, hidden_dim = X.shape

        Q = self.q_proj(X).view(batch_size, seq_len, self.num_head, self.head_dim).transpose(1, 2)
        K = self.k_proj(X).view(batch_size, seq_len, self.num_head, self.head_dim).transpose(1, 2)
        V = self.v_proj(X).view(batch_size, seq_len, self.num_head, self.head_dim).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if mask is not None:
            mask = mask[:, :, :seq_len, :seq_len]
            scores = scores.masked_fill(mask == 0, float("-inf"))


        weight = F.softmax(scores, dim=-1)

        output = weight @ V
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        output = self.o_proj(output)
        return output
