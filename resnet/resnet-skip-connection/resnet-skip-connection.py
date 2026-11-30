import numpy as np

def compute_gradient_with_skip(gradients_F: list, x: np.ndarray) -> np.ndarray:
    """
    Returns the gradient propagated through residual Jacobians.
    """
    gradient = np.asarray(x, dtype = float)

    for J in (gradients_F):
        J = np.asarray(J, dtype=float)
        gradient = gradient @ J + gradient
    return gradient 

def compute_gradient_without_skip(gradients_F: list, x: np.ndarray) -> np.ndarray:
    """
    Returns the gradient propagated through plain Jacobians.
    """
    gradient = np.asarray(x, dtype = float)
    for J in (gradients_F):
        J = np.asarray(J, dtype=float)
        gradient = gradient @ J
    return gradient
    
