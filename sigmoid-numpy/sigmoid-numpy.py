import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    arr = np.asarray(x, dtype=float)
    if np.ndim(arr) == 0:
        return 1/(1 + np.exp(-x))
    else:
        for idx, n in enumerate(arr):
            arr[idx] = 1/(1 + np.exp(-n))

        return arr