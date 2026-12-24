from .attention_single_head import Attention as SingleHeadAttention
from .attention_multi_head import Attention as MultiHeadAttention



_ATTENTION_REGISTRY = {
    "single": SingleHeadAttention,
    "mha": MultiHeadAttention
}


def build_attention(name: str, *args, **kwargs):
    if name not in _ATTENTION_REGISTRY:
        raise ValueError(
            f"Unknown attention: {name!r}, available: {list(_ATTENTION_REGISTRY)}"
        )
    return _ATTENTION_REGISTRY[name](*args, **kwargs)


__all__ = ["SingleHeadAttention", "build_attention"]