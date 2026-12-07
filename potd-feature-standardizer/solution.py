from typing import List


def feature_standardizer(values: List[float], mu: float, sigma: float) -> List[float]:
    """
    values: test feature values.
    mu, sigma: fixed training mean and population standard deviation.

    Return [(x - mu) / sigma for x in values], or all zeros if sigma == 0.
    Never recompute mu/sigma from values.
    """
    # TODO: apply the fixed training statistics, handling sigma == 0.
    stats=[]
    for x in values:
        if sigma == 0:
            stats.append(0)
        else:
            stats.append((x-mu)/sigma)
    return stats
