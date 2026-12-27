# SPDX-License-Identifier: Apache-2.0
"""A 24-bit zero flag with one rematerialized partial product."""
def zero24(b,x,z):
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
    b.init_and(x[0],x[1],w[0])
    b.del_and(w[0],x[2],w[1])
    b.del_and(x[0],x[1],w[0])
    b.free(w)
    b.x(x)

