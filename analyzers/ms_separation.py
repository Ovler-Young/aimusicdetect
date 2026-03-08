import numpy as np


def separate_ms(samples: np.ndarray):
    """Separate stereo audio into Mid and Side channels.

    Args:
        samples: (N, 2) stereo audio array.

    Returns:
        (mid, side) as 1D float32 arrays.
    """
    left = samples[:, 0]
    right = samples[:, 1]
    mid = (left + right) / 2.0
    side = (left - right) / 2.0
    return mid, side
