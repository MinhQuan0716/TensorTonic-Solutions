import math

def elu(x: list, alpha: float = 1.0) -> list:
    """
    Returns ELU applied elementwise to the input values.
    """
    # Write code here
    x_arr = x.copy()
    for i in range(len(x_arr)):
        if x_arr[i] <= 0:
            x_arr[i] = alpha * (math.e**(x_arr[i]) - 1)
    return x_arr