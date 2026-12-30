# SPDX-License-Identifier: Apache-2.0
"""Run without arguments to enumerate. Query one row: python -B sub200_atlas.py 32 47 19."""
from runtime109 import *
from costs_prepare import SpinFreeData_V1 as Spin
import csv, math, zipfile, io
from functools import lru_cache
TARGET=[200,205,215]
BETA=7
@lru_cache(None)
def outer(n):
    m=Spin(1,1,n,76,10,BETA)
    z=m.outer_state_prep_qubit_cost()
    return m.outer_state_prep()+m.givens_rotations(), z['persistent'], z['temporary']
def costs(r,b,c):
    m=Spin(r,b,c,76,10,BETA)
    t,p,h=outer(r*c)
    z=m.inner_state_prep_qubit_cost()
    return int(t+m.inner_state_prep()), int(p+z['persistent']), int(max(h,z['temporary']))
def budget(t,q,goal,lam=47):
    if lam==47: return ((goal*10**6-1)//(47*q)-t)//2
    return math.ceil((goal*10**6/(q*lam)-t)/2)-1
def row(r,b,c,j=5,lam=47):
    t,p,h=costs(r,b,c)
    a=76+r*b
    q=p+7*j+max(h,128-7*j-(a-1).bit_length())
    return dict(R=r,B=b,C=c,J=j,K=(74+j)//j,A=a,RC=r*c,rank_cap=r*min(b,c),T_nl=t,Q=q,
                **{f'ccx{g}':budget(t,q,g,lam) for g in TARGET},M3205=(t+6410)*q*lam/1e6,M3217=(t+6434)*q*lam/1e6)
def records():
    # atlas.zip stores B, R, C, T, heuristic_persistent, heuristic_temp. J and p are free query axes.
    with zipfile.ZipFile('atlas.zip') as archive:
        for name in archive.namelist():
            yield np.load(io.BytesIO(archive.read(name)),allow_pickle=False)
def expand(z,j,goal=200):
    b,r,c,t,p,h=z.astype(np.int64).T
    sel=np.ceil(np.log2(76+r*b)).astype(np.int64)
    q=p+7*j+np.maximum(128-sel-7*j,h)
    return q,budget(t,q,goal)
def generate():
    start=time.monotonic()
    digest=sha(V/'scoreinfra/costs_prepare.py')
    assert digest=='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'
    n=np.arange(300,8192)
    ot,op,oh=np.array([outer(int(i)) for i in n]).T
    # F = -g0. Use a strictly conservative 46.78617 outer envelope.
    lower=math.sqrt(-float(np.load(P/'context.npz')['g0'])*3.914898)
    assert 46.78617<lower<46.78618
    num=0
    cases=0
    with zipfile.ZipFile('atlas.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
        for b in range(1,1973):
            # For B >= 33, the official inner exponent is exactly 4 in this box.
            m=b.bit_length()
            w=(b-1).bit_length()+11
            th=ot+n*((b//16+1) if b>=33 else 1)+76+w+b+1+8*m
            qh=op+7+w+14+m+oh
            if b>=33:
                th+=16*w
                qh=op+7+w+14+m+np.maximum(oh,m-2+15*w+np.ceil(np.log2(n*(b//16+1))).astype(int))
            ok=(th*qh*4678617<21500000000000)
            if not ok.any():continue
            table=np.zeros((8192,3),dtype=np.int32)
            for k in n[ok]:
                table[k]=costs(1,b,int(k))
            cases+=int(ok.sum())
            blocks=[]
            for r in range(1,1972//b+1):
                c=np.arange((299+r)//r,8191//r+1,dtype=np.int32)
                t,p,h=table[r*c].T
                p=p+(r-1).bit_length()
                q=p+7+np.maximum(h,121-(75+r*b).bit_length())
                mask=(t>0)&(t.astype(np.int64)*q*4678617<21500000000000)
                if mask.any():
                    blk=np.stack([np.full_like(c,b),np.full_like(c,r),c,t,p,h],1)[mask]
                    assert blk.max()<65536
                    blocks.append(blk.astype('<u2'))
            if blocks:
                data=np.concatenate(blocks)
                num+=len(data)
                stream=io.BytesIO()
                np.save(stream,data,allow_pickle=False)
                out.writestr(f'b{b:04}.npy',stream.getvalue())
            if b in (1,16,32,47,63,95,127,255,511):
                print(b,cases,num,peak(),time.monotonic()-start,flush=True)
    stats={}
    samples=0
    rng=np.random.default_rng(109)
    for z in records():
        b,r,c,t,p,h=z.astype(np.int64).T
        for bi,ri,ci,ti,pi,hi in z[rng.choice(len(z),min(len(z),6),replace=False)].tolist():
            assert costs(ri,bi,ci)==(ti,pi,hi)
            samples+=1
        for j in range(1,7):
            q,_=expand(z,j)
            for g in TARGET:
                v=stats.setdefault(f'J{j}_{g}',[0]*6)
                pp=budget(t,q,g)
                opt=(((g*10**11-1)//(4678617*q))-t)//2
                assert ((47*q*(t+2*pp)<g*10**6)&(47*q*(t+2*pp+2)>=g*10**6)).all()
                feasible=r*np.minimum(b,c)>=290
                for i,mask in enumerate([opt>=0,pp>=0,(pp>=0)&feasible,(pp>=3205)&feasible,(pp>=3217)&feasible,(pp>=3603)&feasible]):
                    v[i]+=int(mask.sum())
    with open('shortlist.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=row(24,47,17).keys())
        writer.writeheader()
        for b in [*range(32,48),63,95]:
            for r in range(14 if b>47 else 24,min(38,1972//b)+1):
                for c in range(16,31 if b>47 else 27):
                    if r*c<300: continue
                    for j in range(1,7):
                        writer.writerow(row(r,b,c,j))
    info=dict(columns=['B','R','C','T_nl','persistent','temporary'],envelope_lam=46.78617,lower=lower,main_lam=47,width=128,
             counts_fields=['optimistic_p0','nominal_p0','rank290_p0','rank290_p3205','rank290_p3217','rank290_p3603'],
             counts=stats,triples_union=num,BC_pairs_evaluated=cases,additional_direct_checks=samples,
             module_sha256=digest,archive_sha256=sha('atlas.zip'),peak_RSS=peak(),seconds=time.monotonic()-start)
    save('atlas.json',info)
    print(info)
if __name__=='__main__':
    if len(sys.argv)>1:
        for j in range(1,7):
            print(row(*map(int,sys.argv[1:4]),j))
    else: generate()
