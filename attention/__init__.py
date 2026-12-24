from .attention_single_head import Attention as SingleHeadAttention

_ATTENTION_REGISTRY = {
    "single": SingleHeadAttention,
}


def build_attention(name: str, *args, **kwargs):
    if name not in _ATTENTION_REGISTRY:
        raise ValueError(
            f"Unknown attention: {name!r}, available: {list(_ATTENTION_REGISTRY)}"
        )
    return _ATTENTION_REGISTRY[name](*args, **kwargs)


__all__ = ["SingleHeadAttention", "build_attention"]