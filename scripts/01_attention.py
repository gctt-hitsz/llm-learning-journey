import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

# test

@dataclass
class GPTConfig:
    vocab_size: int = 40000      # GPT-1 约 40k BPE
    block_size: int = 512        # 上下文长度
    n_layer: int = 12            # Decoder Block 数
    n_head: int = 12             # 注意力头数
    n_embd: int = 768            # 模型维度
    dropout: float = 0.1
    bias: bool = True
    norm_first: bool = False     # False = Post-Norm，与上一轮口径一致


class CausalSelfAttention(nn.Module):
    """带因果掩码的多头自注意力：每个 token 只能看自己和左侧 token。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0

        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head

        # 一次线性变换同时生成 Q、K、V
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # 下三角因果掩码，注册为 buffer，不参与训练
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer(
            "causal_mask",
            mask.view(1, 1, cfg.block_size, cfg.block_size),
            persistent=False,
        )

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # (B, T, C) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # 缩放点积注意力
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # 因果掩码：未来位置填 -inf
        mask = self.causal_mask[:, :, :T, :T]
        att = att.masked_fill(~mask, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """逐位置前馈网络：Linear -> GELU -> Linear。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """一个 Decoder Block：Masked Self-Attention + FFN。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)
        self.norm_first = cfg.norm_first

    def forward(self, x):
        if self.norm_first:
            # Pre-Norm
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
        else:
            # Post-Norm：残差相加后再 LayerNorm
            x = self.ln_1(x + self.attn(x))
            x = self.ln_2(x + self.mlp(x))
        return x


class GPT(nn.Module):
    """GPT-1 风格的 decoder-only Transformer。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # Token Embedding
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # 可学习位置嵌入
        self.drop = nn.Dropout(cfg.dropout)

        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)

        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # 输入嵌入与输出投影共享权重
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"序列长度 {T} 超过 block_size {self.cfg.block_size}"

        pos = torch.arange(T, device=idx.device)

        # 输入 = Token Embedding + Position Embedding
        x = self.drop(self.wte(idx) + self.wpe(pos))

        # 堆叠 Decoder Block
        for block in self.h:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # 用位置 t 的 logits 预测位置 t+1 的 token
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                targets[:, 1:].reshape(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

        return idx


# -------------------------
# 冒烟测试：用小配置跑通
# -------------------------
if __name__ == "__main__":
    small_cfg = GPTConfig(
        vocab_size=1000,
        block_size=64,
        n_layer=2,
        n_head=4,
        n_embd=64,
        dropout=0.1,
        norm_first=False,
    )
    model = GPT(small_cfg)

    x = torch.randint(0, 1000, (2, 16))
    logits, loss = model(x, targets=x)

    print("logits shape:", logits.shape)  # (2, 16, 1000)
    print("loss:", loss.item())

    out = model.generate(x[:, :1], max_new_tokens=5, top_k=10)
    print("generated shape:", out.shape)
