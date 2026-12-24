from scripts.config import TransformerConfig
from scripts.transformer import Transformer
import torch

small_cfg = TransformerConfig(
    vocab_size=1000,
    block_size=64,
    num_layer=2,
    hidden_dim=64,
    ffn_dim=256,      # 若 config 里有默认值可删
    bias=True,        # 若 config 里有默认值可删
    norm_first=False,

    num_head=8
)

# 在这里切换具体实现
ATTENTION_TYPE = "mha"
FFN_TYPE = "gelu"

model = Transformer(small_cfg, attention_type=ATTENTION_TYPE, ffn_type=FFN_TYPE)

x = torch.randint(0, 1000, (2, 16))
logits, loss = model(x, targets=x)

print("attention:", model.attention_type, "ffn:", model.ffn_type)
print("logits shape:", logits.shape)
print("loss:", loss.item())

# 确认位置编码是 buffer、不是可训练参数
param_names = [n for n, _ in model.named_parameters()]
buffer_names = [n for n, _ in model.named_buffers()]
print("pe in parameters (应为 False):", any("pe" in n for n in param_names))
print("pe in buffers    (应为 True ):", any("pe" in n for n in buffer_names))