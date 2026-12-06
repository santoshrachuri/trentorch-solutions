from typing import Optional


def gqa_memory_advantage(
    b: int, l: int, t: int, hq: int, hkv: int, d: int, bytes_per_scalar: int
) -> Optional[int]:
    """
    b, l, t: batch size, number of layers, cached tokens.
    hq, hkv: number of query heads and key/value heads.
    d: head dimension. bytes_per_scalar: bytes per stored scalar.

    Return None if hq % hkv != 0. Otherwise return
    2*b*l*t*hkv*d*bytes_per_scalar (the KV-cache size in bytes, using
    hkv, never hq).
    """
    # TODO: validate divisibility, then compute the cache size using hkv.
    if hq % hkv == 0:
        return 2*b*l*t*hkv*d*bytes_per_scalar
    else:
        return None
