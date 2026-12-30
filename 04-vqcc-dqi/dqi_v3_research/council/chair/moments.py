# SPDX-License-Identifier: Apache-2.0
"""A common twelve-coordinate summary for the seven S3 quotient contributions.
Also screen substituting these coordinates for arbitrary payload wires."""
from pathlib import Path
import sys, os, json, collections, random
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stress as a
from stress import p, np, S, M, mul, prod, plus, divide, poly, HERE, m, R, lift, ds, rem4, jet_div
def rank7(c,e):
    # The odd block is a subset of the even block. Full rank iff rank(even)=7.
    blk=[]
    for src,n in [(e,4),(c,3)]:
        for i in range(n):
            x=np.zeros((len(src)+i,src.shape[1]),dtype=np.int32)
            x[i:]=src
            blk.append(divide(x,R[::2])[1])
    v=np.stack(blk,axis=0).transpose(2,0,1).copy()
    size=len(v)
    rows=np.arange(size)
    # Pivoting on an arbitrary free coordinate is safe for a rank census only.
    for j in range(7):
        idx=(v[:,j,:]!=0).argmax(axis=1)
        val=v[rows,j,idx]
        coeff=mul(v[rows,:,idx],p.I[val,None])
        coeff[:,j]=0
        v^=mul(coeff[:,:,None],v[:,j:j+1,:])
    return (v!=0).any(axis=2).sum(axis=1)
def moments(X,Xw):
    u,v,w,z=X
    return np.array([z,w,v^z,u^w,v^z^Xw[3],u^w^Xw[2],v^z^Xw[1]])
def contract(top,ss):
    n=len(ss)
    j=prod(top,ss[::-1])
    return j[n:]
def check(D,N,ct):
    b,g,k,q,h,H,s,t,c,e=a.data(D,N)
    batch=D.shape[1]
    T=divide(t,R)[1]
    X=np.zeros_like(s[:4]);Y=X.copy();Xw=X.copy();Yw=X.copy()
    for i in range(1,8):
        L,_=divide(R,a.ms[i]);u=rem4(L,ds[i])
        x,nu=jet_div(rem4(s,ds[i]),u,ds[i])
        y,nv=jet_div(rem4(T,ds[i]),u,ds[i])
        assert nu.all() and nv.all()
        X^=x;Xw^=mul(x,ds[i])
        Y^=y;Yw^=mul(y,ds[i])
    ss=moments(X,Xw);tt=moments(Y,Yw)[:5]
    J=plus(contract(prod(m,g),ss),contract(k,tt))
    ref=divide(plus(prod(prod(m,g),s),prod(k,T)),R)[0]
    assert np.array_equal(J,ref)
    ranks=rank7(c,e)
    ct.update(map(int,ranks))
    return batch
def witness():
    # A full-domain counterexample to exposing all twelve quantities as state.
    # C = E + R_X (X+u), so the entire E,C moment family spans just seven.
    rng=random.Random(761299)
    from join import matrices,project,ms,square,add
    from join import mul as fmul
    for attempt in range(64):
        e=[rng.randrange(4096) for _ in range(15)];u=rng.randrange(4096)
        c=add(e,fmul(R[::2,0].tolist(),[u,1]))
        a0=fmul(ms[0].poly,c);b0=add(fmul(ms[0].poly,e),c)
        if len(a0)!=18:continue
        D=add([0]+square(a0),square(b0))
        if any(not any(j.reduce(D)) for j in ms):continue
        try:fr,z=project(a0,b0,[[1],[1]])
        except ZeroDivisionError:continue
        assert fr[0][4:6]==(c,e)
        mat=matrices(fr,0)
        assert rank7(poly(c),poly(e))[0]==4
        return dict(c=c,e=e,u=u,even_rank=4,odd_rank=3,regular_domain=True,physical_syndrome_proved=False)
    raise AssertionError("no regular example")
def main():
    seed=0x76D310;n=102400
    rng=np.random.default_rng(seed)
    hist=np.bincount(rng.choice(36,size=n,p=p.weights()),minlength=36)
    assert not hist[:18].any()
    ct=collections.Counter();passed=0
    for t,count in enumerate(hist):
        for j in range(0,int(count),4096):
            D,N,xs,es=p.word_sample(t,min(4096,int(count)-j),rng)
            passed+=check(D,N,ct)
    assert passed==n
    result=dict(VERIFIED=dict(scope="J only, same #76 weighted word inputs, no gate schedule",
           seed=seed,passed=passed,wrong_J=0,even_block_rank=dict(ct),rank_loss_witness=witness(),
           frame_independent_word_count=12),PROJECTED=dict(eligible=False))
    print(result)
    (HERE/'moments.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=="__main__":main()
