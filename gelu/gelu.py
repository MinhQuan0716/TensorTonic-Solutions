import math
import numpy as np

def gelu(x: list) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as x.
    """
    # Write code here
    x_arr = np.asarray(x, dtype = float)
    vec_erf = np.vectorize(math.erf)
    for i in range(len(x_arr)):
      x_arr[i] = (x_arr[i]/2) * (1 + vec_erf(x_arr[i] / math.sqrt(2)))
    return x_arr