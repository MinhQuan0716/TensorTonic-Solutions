import numpy as np

def bottleneck_block(x, W1, W2, W3, Ws):
    """
    Returns the bottleneck residual-block output as a nested list.
    """
    W_1 = np.asarray(W1, dtype = float)
    W_2 = np.asarray(W2, dtype = float)
    W_3 = np.asarray(W3, dtype = float)
    W_s = np.asarray(Ws, dtype = float)
    x_arr = np.asarray(x, dtype = float)
    if W_s.size == 0:
        res = np.maximum(0, np.maximum(0, np.maximum(0 ,(x_arr @ W_1)) @ W_2) @ W_3 + x_arr)
    else:
        res = np.maximum(0, np.maximum(0, np.maximum(0, (x_arr @ W_1)) @ W_2) @ W_3 + (x_arr @ W_s))
    return res