# SPDX-License-Identifier: Apache-2.0
"""Astra 94. Exact reachable-state proofs, using the local #84/89/93 compilers."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
import sys, os, gzip,json,hashlib,time,itertools
from pathlib import Path
import numpy as np
from lsb94 import build_cross_lsb_rref
import groups94 as f,columns93 as col,sym85,sym87
from orientation import planted_shift
from leaders import _span
D=Path(__file__).parent.resolve()
def dump(p,z):
    Path(p).write_text(json.dumps(z,indent=2,default=lambda t:t.item())+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ctrl(x,y,checks,plant):
    s=[mask for _,mask in checks]; r=len(s)
    assert len(_span(s))==r and all((v&~sum(7<<(6*j) for j in range(5)))==0 for v in s)
    assert x.shape==y.shape==(1473,5) and np.array_equal(col.gd(x),col.gd(y))
    assert np.array_equal(col.gd(x),col.gd(x[::16])[np.arange(len(x))>>4])
    syn=lambda z:((col.dbits(z)@np.array([col.unpack(i,30) for i in s]).T)&1)
    a,b=syn(x),syn(y)
    d=a^b
    assert np.array_equal(d,d[::16][np.arange(1473)>>4])
    out=dict(r=r,rank_concatenated=len(_span(s+s)),free_msb=15,free_lsb=15-r,checks=checks,
             transitions_changing_syndrome=int(np.any(d,axis=1).sum()),bank_patch=0)
    if plant:
        assert not d.any() and np.array_equal(a,a[::16][np.arange(1473)>>4])
        h=[col.pack(t) for t in a[::16].T]
        base=[(1<<93)-1]+[col.pack((np.arange(93)>>i)&1) for i in range(7)]+[col.pack(t) for t in col.gd(x[::16]).T]
        rank92=len(_span([v&((1<<92)-1) for v in base+h]))
        qr=len(_span(base+h+[v&w for v,w in itertools.combinations(base+h,2)]))
        assert len(_span(h))==r and rank92==13+r and qr==93
        out.update(rank_s=len(_span(h)),bank_columns=h,high_rank92=rank92,quadratic_rank=qr)
    return out
def verify(ops,x,y,path):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    bs=json.dumps(ops,default=lambda v:v.item(),separators=(',',':')).encode()
    path.write_bytes(gzip.compress(bs,compresslevel=5,mtime=0))
    reread=json.loads(gzip.decompress(path.read_bytes()))
    z=sym85.verify_trace(reread,x,y)
    zz=sym87.replay(reread,[sym87.packed(row) for row in x],[sym87.packed(row) for row in y])
    assert z['ccx']==zz['ccx'] and z['nq']==zz['qubits']<=128
    assert z['killed']==z['mutations']==6 and z['checked']==2946 and not any(g[0].startswith('Z_POW') for g in reread)
    z.update(trace=str(path.relative_to(D).as_posix()),sha256=sha(path),phase_all_outcomes=True,hmr_residual=0,z_pow=0)
    return z
def groups(x,y,m,split):
    if split=='87':return f.search(x,y,f.G87,84,8,2)
    if m!=20:return f.search(x,y,f.G555,84,8,2,True)
    X,idx,fan=f.coeffs(x,y)
    for seed in range(89,100):
        try: return f.front(X,fan,1,seed)+[f.group(X,f.G555[2],fan,8,891)]
        except ValueError:pass
    raise ValueError('front')
def compile_case(x,y,m,plant,checks,split,k,path):
    c=ctrl(x,y,checks,plant)
    assert len(f.coeffs(x,y)[1])==m
    gs=groups(x,y,m,split)
    best=None
    for attempt in range(18):
        if split=='555' and not plant:
            if attempt and m==20:
                X,idx,fan=f.coeffs(x,y)
                gs[-1]=f.group(X,f.G555[2],fan,8,891+attempt)
            z=gs[-1]
            late=min(range(5),key=lambda j:sum((p[1]|p[2])>>j&1 for p in z['pairs']))
            z['late']=late
        try:ops,st=f.assemble(x,y,gs,k,84+attempt,True,checks if plant else [])
        except (ValueError,AssertionError):continue
        if not best or st['ccx']<best[1]['ccx']:best=ops,st
        if st['hi']<=80-len(checks)*plant or split=='87':break
    if not best:
        gs[-1].pop('late',None)
        best=f.assemble(x,y,gs,k,84,True,checks if plant else [])
    ops,st=best;v=verify(ops,x,y,path)
    assert st['ccx']==v['ccx']
    v.update(k=k,m=m,planted=plant,split=split,hi=st['hi'],low=st['lo'],W=st['W'],seed=st['seed'],controls=c,stages=st['stages'])
    return v
def fixture(m,plant):
    r=30-m;H,_,checks,syn=build_cross_lsb_rref(r,2026)
    rng=np.random.default_rng(9420+m);hi=np.arange(1473)>>4
    s=rng.integers(0,2,(93,r),dtype=np.uint8)[hi]
    if not plant:s=rng.integers(0,2,(1473,r),dtype=np.uint8)
    def endpoint(s):
        p=rng.integers(0,2,(1473,30),dtype=np.uint8)
        p[:,[j for j,_ in checks]]^=(p@H.T&1)^s
        w=p.reshape(-1,5,6)@(1<<np.arange(6,dtype='u1'))
        return w^((w&32)<<1)^planted_shift(1473)[:,:5]
    x=endpoint(s); y=endpoint(s if plant else s^rng.integers(0,2,(93,r),dtype=np.uint8)[hi])
    return x,y,checks
def main():
    out=[];t=time.time()
    for m in (20,18,16):
        for plant in (False,True):
            x,y,c=fixture(m,plant)
            for split in (['555'] if m==20 else ['555','87']):
                tag=f'm{m}_p{int(plant)}_{split}'; print(tag,'starting',flush=True)
                z=compile_case(x,y,m,plant,c,split,1,D/'synthetic'/(tag+'.json.gz'))
                out.append(z);print(tag,z['ccx'],z['hi'],z['W'],z['nq'],peak_rss(),flush=True)
                dump('stage1.json',dict(rows=out,peak_rss=peak_rss(),elapsed_s=time.time()-t))
    assert peak_rss()<1.2*2**30
if __name__=='__main__':main()
