def value_addition_node(left: dict, right: dict, output_id: str) -> dict:
    """
    Returns an addition node with id, data, grad, op, and the original parents.
    """

    a = left["data"]
    b = right["data"]
    data = a + b
    res_dict = {
        "id": output_id,
        "data": data,
        "grad": 0.0,
        "op": "+",
        "parents": [
            left,right
        ]
    }
    return res_dict
