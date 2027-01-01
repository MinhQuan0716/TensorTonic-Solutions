def trace_reachable_graph(nodes: list, output_id: str) -> tuple:
    """
    Returns a tuple of reachable ID and parent-to-child edge lists.
    """
    parentDict = {}
    reachable = set()
    to_visit = [output_id]
    for node in nodes:
      parentDict[node["id"]] = node["parents"]
    while to_visit:
        curr = to_visit.pop()
        if(parentDict.get(curr) is None):
            continue
        if(curr in reachable):
            continue
        reachable.add(curr)
        to_visit.extend(parentDict[curr])
    reachable_ids = []
    parent_and_child = []
    for node in nodes:
        if(node["id"] in reachable):
            reachable_ids.append(node["id"])
        else:
            continue
        for parent in node["parents"]:
            if parent in reachable:
                parent_and_child.append([parent, node["id"]])
            else:
                continue
    return (reachable_ids,parent_and_child)    
        
        
