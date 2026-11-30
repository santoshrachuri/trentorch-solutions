from typing import Tuple


def kv_cache_accountant(
    b: int, l: int, h: int, d: int, bytes_per_scalar: int, g: int
) -> Tuple[int, int]:
    """
    b: batch size.
    l: number of layers.
    h: attention heads.
    d: head dimension.
    bytes_per_scalar: bytes per scalar (1, 2, or 4).
    g: memory budget in bytes.

    per_token = 2 * b * l * h * d * bytes_per_scalar (keys and values).
    t_max = g // per_token (floor division, exact integers throughout).
    bytes_used = per_token * t_max.
    Return (t_max, bytes_used).
    """
    # TODO: compute per-token bytes exactly, then floor-divide the budget.
    per_token = 2*b*l*h*d*bytes_per_scalar

    t_max = g//per_token
    
    bytes_used = per_token * t_max

    return ((t_max, bytes_used))
