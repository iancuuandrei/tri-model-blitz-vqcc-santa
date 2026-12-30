# SPDX-License-Identifier: Apache-2.0
"""Extend a disjoint terminal arm across one or two shared vertices.
For edge j, move both words j,j+1 by the same XOR correction. Edge j+1
is preserved exactly. Edges j+2 and later have separate incoming batches.
"""
from campaign111 import *
def add_edge(p,q,e,w,o,prior,j,seed):
    assert j-1 in prior and prior[j+1]==16 and j+2 not in prior
    key=slice(5*j,5*j+5)
    nxt=slice(5*j+5,5*j+10)
    prev=slice(5*j-5,5*j)
    old=q.copy()
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    C=cost(q,g,h)*float(4e6*STEP**2);C[:N]*=.08
    x=gpu(q[:,prev]&63,t.long)[:,:,None]^rngs(64)
    D0=gpu((q[:,key]^q[:,nxt])&63,t.long)[:,:,None]
    data=C[:,key].gather(2,x)+C[:,nxt].gather(2,x^D0)
    P=field_masks(seed,14)[:5]
    price=solve(data,i32(codes.lookup(P)),14)
    n=len(q)
    banks=(n+15)//16
    bill=t.zeros((banks,16384),device='cuda',dtype=t.float32)
    bill.index_add_(0,rngs(n)//16,price)
    tag=bill.argmin(1)[rngs(n)//16]
    delta,_=terminal(data,tag,P,36)
    y=(q[:,prev]^cpu(delta).astype('u1'))&63
    y|=(y&32)<<1
    q[:,nxt]^=q[:,key]^y
    q[:,key]=y
    assert np.array_equal(old[:,key]^old[:,nxt],q[:,key]^q[:,nxt])
    prior[j]=16
    rank=check(q,prior,True)
    log('bridge',edge=j,rank=rank['M16'],layout=prior)
def run(p):
    q,e,w,o,layout0,_,parts=opened(p,'q9')
    del parts
    for j in (7,9):
        name='bridge'+str(len(layout0)+1)
        add_edge(p,q,e,w,o,layout0,j,926+j)
        x=re.rawmodel(e)
        audit_trial(name,x,q,w,o,layout0,True,'projection')
        # All interior endpoints now have coded predecessors or successors.
        # Refit the remaining leaders and W before moving to the next arm.
        qc,wc=recover(p,name,q.copy(),e,w,o,[],layout0,True,steps=6)
        grid=Grid(p,qc[N:],wc,e)
        grid.canonical=True
        grid.forbid[:,gpu(mask(layout0),t.bool)]=True
        grid.refit(5,.72)
        grid.sweep(True);grid.sweep(False)
        qc[N:]=(cpu(grid.q).astype(int)%128).astype('u1')
        wc=cpu(grid.w)
        y=cpu(grid.Y.view(-1,D))
        d=density(x.base,lambda z:(y@z)@y,x.d,n=380)
        oc=-(y@d).reshape(len(w),-1)
        wc,oc=co.gap_retract(x,y,wc,oc)
        H=x.base-full(oc.ravel()@co.tensor(co.decode(qc[N:],e),wc))
        qc[:N],err=anneal(qc[:N],e,H,mask(layout0),n=70)
        audit_trial(name,x,qc,wc,oc,layout0,True,'fit')
        del grid
        flush()
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:compiled();run(Problem())
    finally:finish()
