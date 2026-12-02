import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    x_arr = np.asarray(x, dtype = float)
    for i in range(len(x_arr)):
        if x_arr[i] < 0:
            x_arr[i] = x_arr[i] * alpha
    return x_arr
    pass