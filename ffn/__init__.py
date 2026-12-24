from .ffn_gelu import FFN as FFN_GELU

_FFN_REGISTRY = {
    "gelu": FFN_GELU,
    # 以后加： "swiglu": SwiGLUFFN, ...
}


def build_ffn(name: str, *args, **kwargs):
    if name not in _FFN_REGISTRY:
        raise ValueError(
            f"Unknown ffn: {name!r}, available: {list(_FFN_REGISTRY)}"
        )
    return _FFN_REGISTRY[name](*args, **kwargs)


__all__ = ["BaseFFN", "build_ffn"]