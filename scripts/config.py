from dataclasses import dataclass


@dataclass
class TransformerConfig:
    vocab_size: int = 40000      # GPT-1 约 40k BPE
    block_size: int = 512        # 上下文长度，也是位置编码表长度
    num_layer: int = 12            # Decoder Block 数
    hidden_dim: int = 768            # 模型维度
    ffn_dim: int = 4 * hidden_dim
    bias: bool = True
    norm_first: bool = False     # False = Post-Norm

    num_head: int = 1