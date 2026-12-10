from typing import List
from math import sin, cos

def search_query_position(pos: int, d: int) -> List[float]:
    """
    pos: token position. d: embedding dimension.

    For i in [0, d): let k = i // 2, angle = pos / 10000**(2k/d).
    Component i is sin(angle) if i is even, cos(angle) if i is odd.
    Return the d components in index order.
    """
    # TODO: compute k = i // 2 per index, share the angle within each pair.
    result = []
    for i in range(0,d):
        k=i//2
        angle=pos/(10000**(2*k/d))
        if i%2==0:
            result.append(sin(angle))
        else:
            result.append(cos(angle))
    return result
