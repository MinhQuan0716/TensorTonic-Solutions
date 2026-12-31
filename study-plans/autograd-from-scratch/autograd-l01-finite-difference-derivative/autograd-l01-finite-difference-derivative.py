import numpy as np

def finite_difference_derivative(coefficients: list, x: float, h: float) -> tuple[float, float, float]:
    """
    Returns the value at x, the value at x plus h, and the estimated slope.
    """
    fx = 0
    fx_h = 0
    for i in range(len(coefficients)):
        fx += coefficients[i]*x**(i)
        fx_h += coefficients[i]*(x+h)**(i)
    slope = (fx_h - fx) / h
    return (fx,fx_h,slope)
