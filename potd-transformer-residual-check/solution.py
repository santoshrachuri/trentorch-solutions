from typing import List, Tuple
from math import sqrt

def transformer_residual_check(
    x: Tuple[float, float],
    gamma1: Tuple[float, float],
    beta1: Tuple[float, float],
    eps1: float,
    a_matrix: Tuple[Tuple[float, float], Tuple[float, float]],
    c: Tuple[float, float],
    gamma2: Tuple[float, float],
    beta2: Tuple[float, float],
    eps2: float,
    f_matrix: Tuple[Tuple[float, float], Tuple[float, float]],
    d: Tuple[float, float],
) -> List[float]:
    """
    All vectors have length 2. LN(v) uses population variance of v's two
    elements: gamma*(v-mean)/sqrt(var+eps)+beta, elementwise.
    a(v) = A@v + c, f(v) = F@v + d (2x2 matrices, row-major).

    u = x + a(LN(x, gamma1, beta1, eps1))
    y = u + f(LN(u, gamma2, beta2, eps2))
    Return y as [y0, y1].
    """
    # TODO: normalize x (not u) before attention; normalize u (not x) before FFN.

    mean1 = sum(x) / 2
    var1 = sum((v - mean1)**2 for v in x) / 2

    norm1 = [
        gamma1[i] * (x[i] - mean1) / sqrt(var1 + eps1) + beta1[i]
        for i in range(2)
    ]

    transformed1 = [
        sum(a_matrix[i][j] * norm1[j] for j in range(2)) + c[i]
        for i in range(2)
    ]
    u = [x[i] + transformed1[i] for i in range(2)]

    mean2 = sum(u) / 2
    var2 = sum((v - mean2)**2 for v in u) / 2

    norm2 = [
        gamma2[i] * (u[i] - mean2) / sqrt(var2 + eps2) + beta2[i]
        for i in range(2)
    ]
    transformed2 = [
        sum(f_matrix[i][j] * norm2[j] for j in range(2)) + d[i]
        for i in range(2)
    ]
    
    y = [u[i] + transformed2[i] for i in range(2)]

    return y
