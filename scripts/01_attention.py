import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import TransformerConfig


class SinusoidalPositionalEncoding(nn.Module):
    """正弦固定绝对位置编码：偶数维 sin，奇数维 cos，不参与训练。"""

    def __init__(self, block_size: int, hidden_dim: int):
        super().__init__()

        position = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)  # (L, 1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / hidden_dim)
        )  # (hidden_dim/2,)

        pe = torch.zeros(block_size, hidden_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, L, C)

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class Attention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim

        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=cfg.bias)


    def forward(self, X, mask=None):
        batch_size, seq_len, hidden_dim = X.shape

        Q = self.q_proj(X)
        K = self.k_proj(X)
        V = self.v_proj(X)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.hidden_dim)

        if mask is not None:
            mask = mask[:, :seq_len, :seq_len]
            scores = scores.masked_fill(mask == 0, float("-inf"))


        weight = F.softmax(scores, dim=-1)

        output = weight @ V
        output = self.o_proj(output)
        return output


class FFN(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.ffn_dim = cfg.ffn_dim

        self.up = nn.Linear(self.hidden_dim, self.ffn_dim, bias=cfg.bias)
        self.down = nn.Linear(self.ffn_dim, self.hidden_dim, bias=cfg.bias)

    def forward(self, X):
        return self.down(F.gelu(self.up(X)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.hidden_dim = cfg.hidden_dim

        self.layernorm_1 = nn.LayerNorm(self.hidden_dim)
        self.attn = Attention(cfg)
        self.layernorm_2 = nn.LayerNorm(self.hidden_dim)
        self.ffn = FFN(cfg)
        self.norm_first = cfg.norm_first

    def forward(self, X):
        if self.norm_first:
            X = X + self.attn(self.layernorm_1(X))
            X = X + self.ffn(self.layernorm_2(X))
        else:
            X = self.layernorm_1(X + self.attn(X))
            X = self.layernorm_2(X + self.ffn(X))
        return X


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg

        self.Embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_dim)
        self.position = SinusoidalPositionalEncoding(cfg.block_size, cfg.hidden_dim)

        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layer)])
        self.layer_norm = nn.LayerNorm(cfg.hidden_dim)

        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.Embedding.weight  # 输入输出权重共享


    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, idx, targets=None):
        batch_size, seq_len = idx.shape
        assert seq_len <= self.cfg.block_size, f"序列长度 {seq_len} 超过 block_size {self.cfg.block_size}"

        X = self.Embedding(idx)        # (B, T, C)
        X = self.position(X)      # 加正弦位置编码

        for block in self.layers:
            X = block(X)

        X = self.layer_norm(X)
        logits = self.lm_head(X)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
            )

        return logits, loss


# -------------------------
# 冒烟测试
# -------------------------
if __name__ == "__main__":
    small_cfg = TransformerConfig(
        vocab_size=1000,
        block_size=64,
        num_layer=2,
        hidden_dim=64,
        norm_first=False,
    )
    model = Transformer(small_cfg)

    x = torch.randint(0, 1000, (2, 16))
    logits, loss = model(x, targets=x)

    print("logits shape:", logits.shape)   # (2, 16, 1000)
    print("loss:", loss.item())

    # 确认位置编码是 buffer、不是可训练参数
    pe_params = [n for n, _ in model.named_parameters()]
    print("位置编码参数名（应为空）:", pe_params)