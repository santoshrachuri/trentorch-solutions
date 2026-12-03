from typing import List, Tuple


def distributed_gradient_reducer(
    theta: List[float], eta: float, workers: List[Tuple[int, List[float]]]
) -> Tuple[List[float], List[float]]:
    """
    theta: current parameter vector.
    eta: learning rate.
    workers: list of (batch_size, mean_gradient_vector) pairs.

    global_gradient_j = sum_i(n_i * g_i_j) / sum_i(n_i)
    updated_theta_j = theta_j - eta * global_gradient_j
    Return (global_gradient, updated_theta).
    """
    d = len(theta)
    total_samples = 0
    weighted_gradient = [0.0] * d
    
    for n, gradient in workers:
        total_samples += n
        for j in range(d):
            weighted_gradient[j]+=n*gradient[j]

    global_gradient = [
    value / total_samples
    for value in weighted_gradient
]
    updated_theta = []

    for j in range(d):
        updated = theta[j] - eta * global_gradient[j]
        updated_theta.append(updated)
    
    return global_gradient, updated_theta
