from typing import List, Tuple


def quantization_round_trip(
    values: List[float], scale: float
) -> Tuple[List[int], List[float]]:
    """
    values: real values to quantize.
    scale: positive scale s.

    For each x: q = clip(round(x/s), -127, 127) using round-half-away-from-
    zero (never Python's banker's rounding), then x_hat = s*q.
    Return (quantized_ints, dequantized_floats).
    """
    # TODO: round half-away-from-zero, clip the integer code, then dequantize.
    quantized = []
    dequantized = []
    for x in values:
        scaled = x/scale
        rounded = math.floor(scaled + 0.5) if scaled >= 0 else math.ceil(scaled - 0.5)
        clipped = max(-127,min(127,rounded))
        quantized.append(clipped)
        dequantized.append(clipped*scale)
        
    return quantized,dequantized
