import numpy as np

def conv_block(x, W1, W2, Ws):
    """
    Returns the projection residual-block output as a nested list.
    """
    W_1 = np.asarray(W1, dtype = float)
    W_2 = np.asarray(W2, dtype = float)
    W_s = np.asarray(Ws, dtype = float)
    x_arr = np.asarray(x, dtype = float)
    res = np.maximum(0, np.maximum(0, x_arr @ W_1) @ W_2 + (x_arr @ W_s))
    return res
    pass