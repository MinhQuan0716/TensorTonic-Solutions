import numpy as np

def gradient_descent_step(values: list, gradients: list, learning_rate: float) -> tuple[list, float]:
    """
    Returns a fresh list of updated values and the predicted objective change.
    """
    gradient_descent = []
    predicted = 0
    for i in range(len(values)):
        grad_d = values[i] - learning_rate * gradients[i]
        predicted += gradients[i]*(grad_d - values[i])
        gradient_descent.append(grad_d)
    return (gradient_descent,predicted)
