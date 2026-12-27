# SPDX-License-Identifier: Apache-2.0
"""Exact complete-fibre flattening tests and an independent two-sided usage census.
Run from the root of either extracted source after generating release.zip."""
import numpy as np,json
from pathlib import Path
from linear import span
def pack(x):
    return int.from_bytes(np.packbits(x,bitorder='little'),'little')
def columns(arr):
    return [int.from_bytes(x,'little')for x in np.packbits(arr.T,axis=1,bitorder='little')]
def entries(w,j):
    q=np.pad(w,((0,0),(0,(-w.shape[1])%j))).reshape(len(w),-1,j).transpose(1,0,2).copy()
    q[1:]^=q[:-1];return q
def shape(d,b,na,nb,nc):
    n=1<<nc;h=len(d)//n
    x=np.arange(h)
    base=[pack((x>>nb)==j) for j in range(1<<na)]+[pack((x% (1<<nb))==j) for j in range(1<<nb)]
    q=d[:h*n].reshape(h,n,-1)
    t=((q[:,1:]^q[:,0:1])[:,:,:,None]>>np.arange(b))&1
    v=columns(t.reshape(h,-1))
    r=len(span(base));u=len(span(v+base))
    def cost(n):return (1<<n)-1-n
    return dict(full_rows=h,additive_rank=r,difference_rank=len(span(v)),joined_rank=u,required_pool=u-r,
          full_cache=cost(na)+cost(nb)+cost(nc),named_capacity=128-11-d.shape[1]*b-1-cost(na)-cost(nb)-cost(nc))
def decode(q,E,b):
    v=np.zeros((len(q),76));v[:,0]=1
    for j,(p,c) in enumerate(E):
        ang=q[:,j]*(np.pi/(1<<(b-1)))
        v[:,c]=v[:,p]*np.sin(ang);v[:,p]*=np.cos(ang)
    return v
def folded(q,E,b):
    # #37 reverse tree sign rule.
    high=1<<(b-1)
    s=np.zeros((len(q),76),np.int64);out=q.copy()
    for k in reversed(range(75)):
        p,c=E[k];a=s[:,p];v=s[:,c]
        h=(q[:,k]*(1-2*(a^v)))%(high*2)
        flip=(h>>(b-1))^((h>>(b-2))&1)
        out[:,k]=h^(flip*high);s[:,p]=a^flip
    return out
def deadmask(w,E,b):
    x=np.zeros((len(w),76),bool);x[:,0]=True
    mask=np.zeros(w.shape,bool);period=1<<(b-1)
    for k,(p,c) in enumerate(E):
        mask[:,k]=~x[:,p]
        x[:,c]=x[:,p]&(w[:,k]%period!=0)
        x[:,p]&=w[:,k]%period!=period//2
    return mask
def main():
    z=dict(np.load('release/submission.npz'));b=int(z.get('brot',7));j=6 if b==8 else 5
    E=z['tree_edges'];w=z['angle_words'].astype(np.int64)
    dead=deadmask(w,E,b)
    report=dict(dead_cells=int(dead.sum()),dead_by_batch=[int(dead[:,i:i+j].sum())for i in range(0,75,j)],shapes={})
    for a,h,c in [(3,4,4),(4,3,4),(4,4,3),(5,3,3),(3,3,5),(2,4,5)]:
        report['shapes'][f'{a}+{h}+{c}']=[shape(d,b,a,h,c)for d in entries(w,j)]
    for s,rows in report['shapes'].items():print(s,rows[0],min(v['required_pool']for v in rows),max(v['required_pool']for v in rows),flush=True)
    if b==8:
        from dictionary import plan
        ref=decode(w,E,b)
        f=folded(w,E,b)
        zero=w.copy();zero[dead]&=1
        copied=w.copy()
        for i in range(6,75):
            m=dead[:,i]
            copied[m,i]=(copied[m,i-6]&254)|(w[m,i]&1)
        report['gauge']={}
        for name,val in [('input',w),('sign',f),('dead_clear',zero),('dead_copy',copied)]:
            v=decode(val,E,b)
            err=np.minimum(abs(v-ref).max(1),abs(v+ref).max(1)).max()
            assert err<1e-14 and np.array_equal(val&1,w&1)
            g=[]
            for k,d in enumerate(entries(val,j)):
                terms,r,vals=plan(d,b,3,717+139*k)
                assert len(vals)==48
                g.append(dict(k=k,r=r,pairs=len(terms),max_fan=max(t[4].bit_count()for t in terms),
                         wider_than_six=sum(t[4].bit_count()>6 for t in terms)))
            report['gauge'][name]=dict(max_error=float(err),changed=int((w!=val).sum()),mixed_rank=sum(v['r']for v in g),pairs=sum(v['pairs']for v in g),rows=g)
            print(name,report['gauge'][name]['changed'],err,sum(x['r']for x in g),sum(x['pairs']for x in g),flush=True)
    else:
        from sparse_lift import setup_checks
        from symmetry import symmetry
        report['lift_screen']=[]
        z0,_=symmetry('guarded.npz')
        for k in [0,1,5,7,11]:
            for both in [False,True]:
                # Equality when the pivot has no holes. At other pivots
                # these counts only describe the restricted screen.
                K,g,_=setup_checks(z0['angle_words'],dead,k,3,both)
                report['lift_screen'].append(dict(k=k,both=both,free=len(K),restricted=sum((3-len(h))*(4+len(h))for j,l,h,_,_ in g if len(h)<3)))
        print(report['lift_screen'],flush=True)
    Path('dimensions.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()

