# SPDX-License-Identifier: Apache-2.0
"""Rank-bounded QAT diagnostic. Gauge-fix high bits and coarsen the twelve final batches."""
from quantize import *
from evaluate import assignment,metrics
from dual import unpack
def tryrank(src,tag):
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    ctx=np.load('reference.npz')
    M=ctx['v']
    D=pack(np.load('density.npy'))
    dn=D/np.linalg.norm(D)
    U,W=loadvw(src)
    target=M+.00187*np.outer(dn,dn)
    F=Freeze(target,W.shape,7)
    F.reg=priced(np.zeros_like(W),0.,6.6e-6)
    F.step=gpu(np.r_[np.ones(15),np.full(60,4.)]*np.pi/64)
    x=asvec(gpu(encode(U)),gpu(W))
    seq=[.001,.003,.006,.010,.015,.022,.03,.044,.06,.085,.12,.17,.23,.30,.40,.52,.65,.79,.9,1.]
    for frac in seq:
        F.lock(x,frac)
        c=100 if frac<1 else 600
        x=train(F,x,steps=c,hist=10,update=min(c,200),eps=.0007,report=c)
    a,w=F.split(x)
    w=cpu(w).astype(float)
    q=words(cpu(a).astype(float),7)
    assert np.all(q[:,:,15:]%4==0)
    y=makeY(from_words(q,7),w)
    off=-y@D
    H=ctx['a']-unpack(off@y)
    ev,e=np.linalg.eigh(H)
    c=float(ctx['g0'])+np.sum(abs(ev)-ev)
    scale=np.sqrt(.5*np.sum(off**2)/(3.914901-c))
    off=off.reshape(w.shape[0],-1)/scale
    w=w*scale
    ow=words(encode(e.T),7)
    ow[:,15:]=(np.rint(ow[:,15:]/4).astype(np.int64)*4)%128
    Q=canonical(np.concatenate([ow,q.reshape(-1,n-1)]),7)
    rows=from_words(Q,7)
    y=makeY(rows[n:].reshape(U.shape),w)
    h=ctx['a']-unpack(off.ravel()@y)
    result=metrics(h,float(ctx['g0']),w,off,rows[:n],np.linalg.norm(y.T@y-M))
    rr=ranks(Q,7)
    assert sum(rr)<=340
    info=dict(shape=w.shape,brot=7,rank_sum=sum(rr),ranks=rr,source=src,**result)
    print(tag,info,flush=True)
    Path(tag+'.json').write_text(json.dumps(info,indent=2))
    np.savez(tag+'.npz',angle_words=Q,w=w,offset=off,bits=7)
if __name__=='__main__':
    for c in (48,45,46,47):
        tryrank('boost_9_127_48_pos' if c==48 else 'warm127c'+str(c),'lowrank'+str(c))
