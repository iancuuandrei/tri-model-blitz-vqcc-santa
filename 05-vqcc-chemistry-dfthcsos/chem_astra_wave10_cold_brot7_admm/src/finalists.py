# SPDX-License-Identifier: Apache-2.0
"""Exact left/right Givens reorientation and C sweep at 127."""
from moves import *
from measure import evaluate
def orient(q,E):
    # Representative choice is independent of the actual orbital labelling.
    # Swapping children complements the angle in units of pi/64.
    labels={i:(i,1) for i in range(n)}
    out=E.copy();new=q.copy()
    for k in range(n-2,-1,-1):
        p,r=E[k]
        a,l=labels[p];b,h=labels.pop(r)
        if b==0 or (a!=0 and h>l):
            a,b=b,a
            new[...,k]=(32-new[...,k])%128
        labels[p]=a,l+h
        out[k]=a,b
    assert labels=={0:(0,n)}
    dev=np.max(np.abs(decode_on(q,E)-decode_on(new,out)))
    assert dev<1.e-13
    print('equivalent orientation',tree_info(E),tree_info(out),dev,flush=True)
    return new,out
def candidates(src,dst,sweeps):
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    target=M+.00205*np.outer(D,D)
    q,W,E=load_grid(src)
    q,E=orient(q,E)
    assert W.shape==(9,127,48)
    W=refit(q,W,E,target,1950,2.4e-7)
    grid_save(dst+'fit',q,W,E,M)
    improve(dst+'fit',dst+'pol',sweeps,2.4e-7,5)
    q,W,E=load_grid(dst+'pol')
    for c in (48,47,46,45):
        wc=cuts(q,W,E,c) if c<48 else W
        wc=refit(q,wc,E,target,1950,2.0e-7)
        grid_save(dst+str(c),q,wc,E,M)
        clear()
if __name__=='__main__':
    init()
    candidates(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    clear()
