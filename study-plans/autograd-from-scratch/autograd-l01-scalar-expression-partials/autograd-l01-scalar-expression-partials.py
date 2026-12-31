def scalar_expression_partials(a: float, b: float, c: float, h: float) -> tuple[float, float, float, float]:
    """
    Returns the expression value and numerical partials for a, b, and c.
    """
    d = (a*b) + c 
    d_a = ((a+h)*b + c - d) / h
    d_b = ((b+h)*a + c - d) / h
    d_c = ((a*b +c +h ) -  d) /h
    return (d,d_a,d_b,d_c)
