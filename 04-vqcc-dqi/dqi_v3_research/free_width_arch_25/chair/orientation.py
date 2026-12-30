# SPDX-License-Identifier: Apache-2.0
"""Degree flags under the two public orientations of the 70 moments."""
from pathlib import Path
import sys, hashlib, json, importlib.util
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent
path=LAB/'free_width_arch_24'/'max_twisted'/'check.py'
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
assert digest(path)=='399c49e8d09c1021fd4973ee81bb699f11fd41bc4a164940a91709217872c6a3'
spec=importlib.util.spec_from_file_location('r24_twisted',path)
tw=importlib.util.module_from_spec(spec);spec.loader.exec_module(tw)
j=tw.j
M,root,inv,zeros,eq,groups=tw.M,tw.root,tw.inv,tw.zeros,tw.eq,tw.groups
def finish(tag,ver,**extra):
    if '--fast' in sys.argv:return
    q=ROOT/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=ver,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**extra))
    if '--replay' in sys.argv:assert json.loads(q.read_text('utf-8-sig'))==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)
def invert_support(d):
    # Normalize twice to recover d exactly including its high coefficient.
    out=zeros(*d.shape)
    for h,ids in groups(j.first(d)):
        out[h:,ids]=M(d[h:,ids][::-1],M(d[35,ids],inv[d[h,ids]]))
    return out
def gap(d):
    x=root[d]
    g=zeros(d.shape[-1]); n=zeros(len(g))
    for ids,r,qs in j.sectors(x[::2],x[1::2]):
        g[ids]=max([len(q)-1 for q in qs]+[0])
        n[ids]=sum(len(q)>2 for q in qs)
        assert sum(len(q)-1 for q in qs)==17-len(r[-1])+1
    return g,n
def cohorts():
    rows,p=j.dw.data()
    start=0
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        limit=2048 if '--fast' in sys.argv and name=='weighted' else length
        for pos in range(0,limit,2048):
            k=min(limit-pos,2048)
            sl=slice(start+pos,start+pos+k)
            d=rows[sl,:36].T.astype(np.int32)
            stream=j.data6()[j.COHORTS[name]][pos:pos+k,:70].T.astype(np.int32)
            yield name,d,p[sl].T.astype(np.int32),stream
        start+=length
def scan():
    rep={}
    for name,d,p,stream in cohorts():
        a=invert_support(d);eq(d,invert_support(a))
        eq(j.series(d[::-1],stream,70),np.vstack((p[::-1],zeros(*p.shape))))
        t=j.series(a[::-1],stream[::-1],70);assert not t[35:].any()
        x,k=gap(d);y,l=gap(a)
        u=rep.setdefault(name,Counter())
        u.update(rows=len(x),direct_large=int(sum(x>2)),reverse_large=int(sum(y>2)),
                 both_large=int(sum(np.minimum(x,y)>2)),both_any=int(sum(np.minimum(x,y)>1)),
                 direct_events=int(k.sum()),reverse_events=int(l.sum()))
        for i,jj in zip(x,y):u['pair_'+str(i)+'_'+str(jj)]+=1
    print(rep,flush=True)
    finish('orientation',dict(cohorts=rep,failed=0,source=digest(path)),scope='Changing the orientation of a moment input only. No branch selection provided.')
if __name__=='__main__':scan()
