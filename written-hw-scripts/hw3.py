function Value(state)
    if state is leaf then
        u ← Utility(state)
        v ← Utility(state)
    return (u, v)

    if state is Max-Node then
        return Max-Value(state)
    else
        return Min-Value(state)

function Max-Value(state)
    uList ← [ ], vList ← [ ]
    for successor in Successors(state) do
        (u0 , v 0 ) ← Value(successor )
        uList.append(u0 )
        vList.append(v0 )
    u ← max(uList)
    v ← max(vList)
    return (u, v)

function Min-Value(state)
    uList ← [ ], vList ← [ ]
    for successor in Successors(state) do
        (u0, v0 ) ← Value(successor )
        uList.append(u0 )
        vList.append(v0)

    u ← min(uList)
    v ← max(vList)
    return (u, v)

