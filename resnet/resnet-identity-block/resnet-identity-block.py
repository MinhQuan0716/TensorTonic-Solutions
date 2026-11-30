import numpy as np

def identity_block(x, W1, W2):
    """
    Returns the identity residual-block output as a nested list.
    """
    W_1 = np.array(W1, dtype = float)
    W_2 = np.array(W2, dtype = float)
    s = np.maximum(0,(np.maximum(0, x @ W_1.T)@ W_2.T) + x)
    return s
    pass