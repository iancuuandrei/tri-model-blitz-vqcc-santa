# SPDX-License-Identifier: Apache-2.0
"""Choose a pivot for a two-product decision or fall back to a borrowed line."""
from core import *
from logic import evaluate
def cubic(c,ws,t,p):
    # g0=L R, out=A (D+g0) xor affine. Seek a direction e with
    # L.e=R.e=A.e=0, D.e=1, on which a reversible shear stores g0.
    n=len(ws)
    g,h=p['gates']
    if n in h['left']:h=dict(left=h['right'],right=h['left'])
    assert h['right'].count(n)==1
    d=[x for x in h['right'] if x!=n]
    forms=(g['left'],g['right'],h['left'],d)
    scores=[]
    for e in range(1,1<<n):
        if [sum((e>>x)&1 for x in b)%2 for b in forms]==[0,0,0,1]:
            scores.append((e.bit_count(),e))
    if not scores:return False
    e=min(scores)[1]
    sel=[i for i in range(n) if e>>i&1]
    i=sel[0]
    def shear():
        for j in sel[1:]:c.cx(ws[i],ws[j])
        evaluate(c,ws,[a for a in g['left'] if a!=i],[a for a in g['right'] if a!=i],
                 lambda a,b:c.ccx(a,b,ws[i]))
        for j in sel[1:]:c.cx(ws[i],ws[j])
    shear()
    evaluate(c,ws,h['left'],d,lambda a,b:c.ccx(a,b,t))
    shear()
    for j in p['outputs'][0]:
        assert j!=n
        if j<n:c.xor(t,ONE if j==-1 else ws[j])
    return True

