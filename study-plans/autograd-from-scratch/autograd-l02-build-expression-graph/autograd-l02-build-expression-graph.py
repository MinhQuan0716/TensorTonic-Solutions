import operator
def build_expression_graph(leaves: list, operations: list) -> tuple:
    """
    Returns a tuple of the node list and final node ID.
    """
    OPS = {
    "+": operator.add,
    "*": operator.mul
   }
    node_value = {}
    node_list = []
    final_node_id = ""
    for i in range(len(leaves)):
       node_value[leaves[i]["id"]] = leaves[i]["data"]
       parent_dict = {
           "id": leaves[i]["id"],
           "data": leaves[i]["data"],
           "op": "",
           "grad": 0.0,
           "parents":[]
       }
       node_list.append(parent_dict)
    if(len(operations) == 0):
        final_node_id = "only"
    for j in range(len(operations)):
        final_node_id = operations[j]["id"]
        left_node = node_value[operations[j]["left"]]
        right_node = node_value[operations[j]["right"]]
        func = OPS[operations[j]["op"]]
        op_res = func(left_node,right_node)
        node_value[operations[j]["id"]] = op_res
        op_dict = {
            "id": operations[j]["id"],
            "data": op_res,
            "grad": 0.0,
            "op": operations[j]["op"],
            "parents": [
                operations[j]["left"],operations[j]["right"]
            ] 
        }
        node_list.append(op_dict)
    return (node_list,final_node_id)
