from typing import List, Tuple


def rochester_normal_equation(
    points: List[Tuple[float, float]], queries: List[float]
) -> Tuple[float, float, List[float]]:
    """
    points: list of (x, y) pairs.
    queries: x values to predict at.

    x_mean, y_mean are the means of the x's and y's.
    w1 = sum((x-x_mean)*(y-y_mean)) / sum((x-x_mean)**2), or 0 if that
    denominator is 0.
    w0 = y_mean - w1*x_mean.
    Return (w0, w1, [w0 + w1*q for q in queries]).
    """
    n = len(points)
    xs = [x for x,y in points]
    ys = [y for x,y in points]

    x_mean = sum(xs)/n
    y_mean = sum(ys)/n

    numerator = 0
    denominator=0
    for x, y in points:
        numerator += (x-x_mean) * (y-y_mean)
        denominator += (x-x_mean)**2
    if denominator == 0:
        w1 = 0
    else:
        w1 = numerator / denominator
    w0 = y_mean- w1*x_mean

    predictions = [w0 + w1 * q for q in queries]

    return w0,w1,predictions
