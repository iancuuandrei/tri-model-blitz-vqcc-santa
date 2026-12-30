"""Compress q(q+1) into four rows of linear forms without a work register.
An edge denotes q[i] XOR q[j] in column i+j-2. The graph of each row
is a forest, so every edge fits on its child wire by a change of basis.
"""
from shell_gate import C,G
ROWS=[[[0,2],[0,3],[0,4],[1,4],[1,5],[0,7],[2,6]],[[1,2],[1,3],[0,5],[2,4],[2,5],[3,6],[3,7]],[[2,3],[0,6],[1,6],[3,5],[4,5],[4,7],[6,7]],[[3,4],[1,7],[2,7],[4,6],[5,6],[5,7]]]
def add(c):
    assert sorted(e for row in ROWS for e in row)==[[i,j] for i in range(7) for j in range(i+1,8) if i+j>=2]
    C.plus(c,C.V+[C.ONE],G[6:])
    c.flip(G)
    for row in ROWS:
        left={tuple(e) for e in row}
        lo=min(i+j-2 for i,j in left)
        src=[None]*(15-lo)
        at=len(c.ops)
        while left:
            degree=[sum(i in e for e in left) for i in range(8)]
            i=degree[:7].index(1)
            e=next(e for e in left if i in e)
            left.remove(e)
            j=sum(e)-i
            pos=i+j-2-lo
            assert src[pos] is None
            src[pos]=C.V[i]
            c.xor(C.V[i],C.V[j] if j<7 else C.ONE)
        undo=c.mirror(c.ops[at:])
        C.plus(c,src,G[lo:])
        c.ops.extend(undo)
    c.flip(G)
