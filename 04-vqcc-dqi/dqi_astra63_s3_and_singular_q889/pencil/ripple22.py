# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""A 24-bit zero flag using 21 helpers and a measured three-control prefix."""
calls=0
def zero24(b,x,z):
    global calls
    calls+=1
    assert len(x)==24
    b.x(x)
    w=b.alloc_qubits(21)
    # First two products. Free the first slot as soon as the second is live.
    b.init_and(x[0],x[1],w[0])
    b.init_and(w[0],x[2],w[1])
    b.del_and(x[0],x[1],w[0])
    line=[*w[1:],w[0]]
    for i in range(1,21):b.init_and(line[i-1],x[i+2],line[i])
    b.ccx(line[20],x[23],z)
    for i in reversed(range(1,21)):b.del_and(line[i-1],x[i+2],line[i])
    # The retained prefix equals x0*x1*x2 in these complemented coordinates.
    # HMR retires it. Only outcome one owes a phase on the original controls.
    mask=b.alloc_bits(1)
    b.hmr(w[1],mask[0])
    b.push_condition(mask[0])
    b.ccz(x[0],x[1],x[2])
    b.pop_condition()
    b.free(mask)
    b.free(w)
    b.x(x)

