"""Conditional cost witnesses with both output and low rank. No chemistry implied."""
from synth import *
from grid import csvsave
from costing import pricing
from chem import official,official_raw
import collections
def transform(x,m,L,J,M):
    """Keep the original pure-high and pure-low components. Project the
    remaining tensor to a common low feature span and a fixed output span."""
    low,high,_,_,_=split(x,M,J)
    n=len(x);H=len(high)
    additive=low[np.arange(n)%M]^high[np.arange(n)//M]
    mix=np.zeros((H,M),dtype='u8')
    mix.ravel()[:n]=x^additive
    def mobius(v):
        for j in range(M.bit_length()-1):
            t=v.reshape(-1,2,1<<j);t[:,1]^=t[:,0]
    mobius(mix)
    ids=sorted(range(1,M),key=lambda j:(j.bit_count(),j))[:L]
    mix[:,[k for k in range(M) if k not in ids]]=0
    mobius(mix)
    if n%M:mix[-1]=0  # choose a purely additive partial last bank
    y=mix.ravel()[:n]&((1<<m)-1)
    rng=random.Random(79)
    for j in range(m,6*J):
        row=rng.randrange(1,1<<m)
        y|=((np.bitwise_count(y&row)&1).astype('u8')<<j)
    return y^additive
def run(c,J,m,L,raw):
    f=np.load('inputs/'+c+'_ref.npz')
    q=f['angle_words'];e=f['tree_edges'];w=f['W'];o=f['H2_I']-w.sum(1)
    n=len(q);K=math.ceil(75/J)
    G=high_label((n+31)//32,J)
    g=G[np.arange(n)//32]
    u=plant(q,e,g)
    if 75%J:u=np.pad(u,((0,0),(0,J-75%J)))
    prev=np.zeros((n,J),'u1')
    traces=[];allq=[]
    for k in range(K):
        src=u[:,J*k:J*(k+1)]
        special=k==0 or (J==6 and k==K-1)
        if special:curr=src.copy()
        else:
            d=payload(src)^payload(prev)
            curr=words(payload(prev)^transform(d,m,L,J,32),J,g)
        M=16 if n==1473 and special else 32
        G0=G if M==32 else g[::16]
        info=compile_one((prev,curr,G0,np.zeros_like(prev,bool)),M,use_dead=False)
        if not special:
            assert info['m']==m and info['writes']<=math.ceil(L*m/2), (m,L,k,info)
        traces.append(info)
        prev=curr;allq.append(curr)
    qnew=np.hstack(allq)
    assert not qnew[:,75:].any()
    v=official(qnew[:,:75],e,w,o,raw)
    total=sum(x['ccx'] for x in traces)
    tag=f'{c}_J{J}_m{m}_L{L}'
    p=pricing(w.shape,J,total)
    rec=dict(tag=tag,A=n,J=J,mixed=m,low_rank=L,first=traces[0]['ccx'],last=traces[-1]['ccx'],
        max_q=max(x['nq'] for x in traces),ccx=total,**p,actual_e1_mHa=v['error_1']*1e3,actual_e2_mHa=v['error_2']*1e3,
        actual_lambda=v['lambda_eff'],chem_pass=bool(v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and max(v['error_1'],v['error_2'])<=.020))
    save('results/'+tag+'.json',dict(summary=rec,traces=traces,official=v))
    np.savez('tests/'+tag+'.npz',angle_words=qnew[:,:75],tree_edges=e)
    print(rec,flush=True)
    check()
    return rec
if __name__=='__main__':
    raw=official_raw();records=[]
    for c,J,m,L in [('R11B',5,14,6),('R11B',5,14,7),('R11B',5,14,8),('R11B',5,18,5),('R11B',5,22,4),('B28',5,14,8),('B28',5,18,6),('B28',6,14,5)]:
        records.append(run(c,J,m,L,raw))
        csvsave('conditional_passes.csv',records)
