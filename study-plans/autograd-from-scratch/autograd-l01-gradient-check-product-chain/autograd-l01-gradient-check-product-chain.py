import math

def gradient_check_product_chain(
    a: float,
    b: float,
    c: float,
    f: float,
    h: float,
) -> tuple[float, list, list, float]:
    """
    Returns loss, analytic gradients, numerical gradients, and maximum error.
    """
    e = (a*b+c)
    l = e*f
    analytic = []
    numerical = []
    res = 0
    a_grad_analyic = b*f
    b_grad_analyic = a*f
    c_grad_analyic = f
    f_grad_analyic = e
    a_numerical = (((a+h)*b+c)*f-l) / h
    b_numerical = (((b+h)*a+c)*f-l) / h
    c_numerical = ((a*b+c+h)*f - l ) / h
    f_numerical = ((a*b+c)*(f+h) - l) / h
    analytic.append(a_grad_analyic)
    analytic.append(b_grad_analyic)
    analytic.append(c_grad_analyic)
    analytic.append(f_grad_analyic)
    numerical.append(a_numerical)
    numerical.append(b_numerical)
    numerical.append(c_numerical)
    numerical.append(f_numerical)
    for i, j in zip(analytic,numerical):
        res = max(abs(i - j),res)
    return (l,analytic,numerical,res)
