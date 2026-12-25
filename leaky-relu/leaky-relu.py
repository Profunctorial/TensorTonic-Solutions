import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    y = np.asarray(x, dtype=float)

    w = np.minimum(0, alpha * y) 
    z = np.maximum(0, y)

    return np.asarray(w + z)