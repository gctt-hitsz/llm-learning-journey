import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import TransformerConfig
from attention import build_attention
from ffn import build_ffn


class SinusoidalPositionalEncoding(nn.Module):
    """正弦固定绝对位置编码：偶数维 sin，奇数维 cos，不参与训练。"""

    def __init__(self, block_size: int, hidden_dim: int):
        super().__init__()

        position = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / hidden_dim)
        )

        pe = torch.zeros(block_size, hidden_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TransformerBlock(nn.Module):
    def __init__(
        self,
        cfg: TransformerConfig,
        attention_type: str = "base",
        ffn_type: str = "base",
    ):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim

        self.layernorm_1 = nn.LayerNorm(self.hidden_dim)
        # 每个 block 独立构建自己的注意力 / FFN 实例，避免跨层共享参数
        self.attn = build_attention(attention_type, cfg)
        self.layernorm_2 = nn.LayerNorm(self.hidden_dim)
        self.ffn = build_ffn(ffn_type, cfg)
        self.norm_first = cfg.norm_first

    def forward(self, X, mask=None):
        if self.norm_first:
            X = X + self.attn(self.layernorm_1(X), mask)
            X = X + self.ffn(self.layernorm_2(X))
        else:
            X = self.layernorm_1(X + self.attn(X, mask))
            X = self.layernorm_2(X + self.ffn(X))
        return X


class Transformer(nn.Module):
    def __init__(
        self,
        cfg: TransformerConfig,
        attention_type: str = "base",
        ffn_type: str = "base",
    ):
        super().__init__()
        self.cfg = cfg
        self.attention_type = attention_type
        self.ffn_type = ffn_type

        self.Embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.position = SinusoidalPositionalEncoding(cfg.block_size, cfg.hidden_dim)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(cfg, attention_type, ffn_type)
                for _ in range(cfg.num_layer)
            ]
        )
        self.layer_norm = nn.LayerNorm(cfg.hidden_dim)

        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.Embedding.weight  # 输入输出权重共享

        self.apply(self._init_weights)  # 原代码定义了但没调用，补上

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, mask=None):
        batch_size, seq_len = idx.shape
        assert seq_len <= self.cfg.block_size, (
            f"序列长度 {seq_len} 超过 block_size {self.cfg.block_size}"
        )

        X = self.Embedding(idx)   # (B, T, C)
        X = self.position(X)

        for block in self.layers:
            X = block(X, mask)

        X = self.layer_norm(X)
        logits = self.lm_head(X)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
            )

        return logits, loss