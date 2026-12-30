"""One fixed layout per projected chain, first loader and terminal padding included."""
from synth import *
from grid import csvsave
import csv
def shape(n):
    return {1219:(9,127,45),1346:(10,127,43),1473:(11,127,37),1840:(28,63,24)}[n]
def encode_projected(x,J,m):
    # Dense fixed linear embedding on two lane groups, each group with
    # systematic low bits. The final zero padding follows from linearity.
    rng=random.Random(792)
    out=np.zeros(len(x),'u8')
    for off,width,r in [(0,18,(m+1)//2),(18,6*J-18,m//2)]:
        for i in range(width):
            p=1<<i if i<r else rng.randrange(1,1<<r)
            out|=((np.bitwise_count((x>>off)&p)&1).astype('u8')<<(off+i))
    return out
def chain(n,J,m,M=16,order=None):
    f='B28_ref' if n==1840 else 'R11B_ref'
    z=np.load('inputs/'+f+'.npz');q=z['angle_words'][:n];e=z['tree_edges']
    if order is not None:q=q[order]
    G=high_label((n+M-1)//M,J)
    g=G[np.arange(n)//M]
    w=plant(q,e,g)
    if 75%J:w=np.pad(w,((0,0),(0,J-75%J)))
    prev=np.zeros((n,J),'u1')
    res=[]
    for k in range(w.shape[1]//J):
        curr=words(encode_projected(payload(w[:,k*J:k*J+J]),J,m),J,g)
        if k==12 and J==6:curr[:,3:]=0
        row=compile_one((prev,curr,G,np.zeros_like(curr,bool)),M,use_dead=False)
        row.update(k=k)
        assert row['m']==m
        res.append(row)
        prev=curr
    assert J!=6 or not prev[:,3:].any()
    return res
def original_price():
    rows=[]
    for name,k in [('2x7',12),('2x7',14),('2x6',12),('2x6',14),('1x8',14)]:
        case='R11B_'+name
        for M in [16,32]:
            data=fixture(1473,5,None,M,case,k)
            row=compile_one(data,M,use_dead=False,path=f'circuits/{case}_{k}_{M}')
            row.update(case=case,k=k)
            rows.append(row)
            print('real',case,k,M,row['m'],row['ccx'],flush=True)
    csvsave('results/released_loaders.csv',rows)
def projected():
    detail=[];summary=[]
    for n in [1219,1346,1473,1840]:
        for m in [14,18,22,20,16]:
            for J in [5,6]:
                M=32 if n==1840 and J==6 else 16
                order=None
                if m==14 and n!=1840:order=np.load(f'circuits/quad_{n}_{J}_{m}_order.npy')
                z=chain(n,J,m,M,order)
                for x in z:detail.append(x)
                s=dict(A=n,J=J,active=m,radix=M,K=len(z),order='quad' if order is not None else 'source',
                    first=z[0]['ccx'],last=z[-1]['ccx'],interior_min=min(x['ccx'] for x in z[1:-1]),
                    interior_max=max(x['ccx'] for x in z[1:-1]),pass_ccx=sum(x['ccx'] for x in z),
                    peak_q=max(x['nq'] for x in z),directional_cases=sum(x['checked'] for x in z))
                summary.append(s);csvsave('results/chain_detail.csv',detail);csvsave('results/chain_summary.csv',summary)
                print(s,flush=True)
if __name__=='__main__':
    start=time.perf_counter();original_price();projected()
    save('results/chain_run.json',dict(peak_rss=check(),seconds=time.perf_counter()-start))
