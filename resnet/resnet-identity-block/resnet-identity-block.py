import numpy as np

def identity_block(x, W1, W2):
    """
    Returns the identity residual-block output as a nested list.
    """
    x_arr = np.asarray(x, dtype=float)
    W_1 = np.asarray(W1, dtype=float)
    W_2 = np.asarray(W2, dtype=float)

    h = x_arr @ W_1.T
    np.maximum(0.0, h, out=h)      # In-place ReLU (no extra array allocated)

    out = h @ W_2.T
    out += x_arr                   # In-place skip connection
    np.maximum(0.0, out, out=out)  # In-place output ReLU

    return out.tolist()