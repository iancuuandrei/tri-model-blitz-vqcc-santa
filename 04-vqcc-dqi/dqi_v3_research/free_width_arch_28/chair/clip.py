# SPDX-License-Identifier: Apache-2.0
"""A clipped count of zero digit pairs. Only one transient prefix bit survives
a zero test. A power-of-two prefix becomes the next permanent bit directly.
All R27 inputs have their original common scale and the inverted support.
"""
import sys,hashlib,importlib.util,json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT.parent
sys.path.insert(0,str(LAB/'free_width_arch_25'/'chair'))
from three_scan import fixture_set,dense_opening,geometry,all_path,ag,pack,g,sha,eq,mul,I,first,linear_ops
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text('utf-8-sig'))
def member():
    p=LAB/'free_width_arch_24'/'neon_compat'/'check.py'
    assert digest(p)=='48f19ccdc577fea66d6181c9269dd295f23dc88c128b4881d00e3f7b19299e15'
    sp=importlib.util.spec_from_file_location('dqi28_compat',p)
    a=importlib.util.module_from_spec(sp);sp.loader.exec_module(a)
    return a
A=member()
def finish(tag,v,**proj):
    if '--fast' in sys.argv:return
    q=ROOT/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,**proj))
    if '--replay' in sys.argv:assert load(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def power(k):return k and not (k&(k-1))
def detect(s,bits,r,dst,cap):
    # min(s0,r) <= r, so exceeding all one-bits of r means equality.
    ctrls=[q for i,q in enumerate(bits) if r&(1<<i)]
    assert len(ctrls)>=2
    A.and_xor(s,ctrls,dst,cap)
def add_clip(s,bits,r,hit):
    delta=r^(r-1)
    for i,q in enumerate(bits):
        if (delta>>i)&1:s.cx(hit,q)
def count_pairs(s,D,cap,old=None):
    if old is None:
        bits=[];hit=None
        for r in range(1,18):
            new=s.alloc(1)
            A.zero_xor(s,D[2*r-2]+D[2*r-1],new,hit,cap)
            if r>1 and not power(r-1):
                detect(s,bits,r-1,hit,cap);s.release(hit)
            add_clip(s,bits,r,new)
            if power(r):bits.append(new)
            hit=new
        detect(s,bits,17,hit,cap);s.release(hit)
        return bits
    bits=old.copy()
    hit=s.alloc(1)
    detect(s,bits,17,hit,cap)
    for r in range(17,0,-1):
        if power(r):assert bits.pop()==hit
        add_clip(s,bits,r,hit)
        if r==1:prev=None
        elif power(r-1):prev=bits[-1]
        else:
            prev=s.alloc(1)
            detect(s,bits,r-1,prev,cap)
        A.zero_xor(s,D[2*r-2]+D[2*r-1],hit,prev,cap)
        s.release(hit)
        hit=prev
    assert not bits and hit is None
def adapt(s,D,N,layers,cap,back=False):
    begin=s.t_count();live=s.live
    if back:
        bits=[None]*5
        for layer in layers:
            k=layer['k'];bits[k]=s.alloc(1)
            A.quad_zero_xor(s,D,layer['signature_delta'],bits[k],cap)
    else:bits=count_pairs(s,D,cap)
    front=s.t_count()-begin
    for layer in (layers if back else reversed(layers)):
        for row in ((N,D) if back else (D,N)):
            A.controlled_layer(s,bits[layer['k']],row,layer,back)
    body=s.t_count()-front-begin
    if back:count_pairs(s,D,cap,bits)
    else:
        for layer in reversed(layers):
            k=layer['k']
            A.quad_zero_xor(s,D,layer['signature_delta'],bits[k],cap)
            s.release(bits[k])
    assert s.live==live and not any(s.v[i] for i in s.spare)
    tail=s.t_count()-front-body-begin
    assert body==2772
    return dict(order_T=tail if back else front,controlled_T=body,signature_T=front if back else tail)
def witness(quick):
    # Exact same order as R27. All independent local test controls are
    # consumed by the outside checker, never by the gates.
    x,y,raw,oracle,support=fixture_set(quick)
    if not quick:
        r=load(LAB/'free_width_arch_27'/'receipts'/'combined_scan.json')['VERIFIED']
        assert sha(x)==r['physical']['input_sha'] and sha(raw)==r['raw_sha']
    return x,raw,oracle,support
def padded(t,layers):
    target=np.empty_like(t);dist=Counter()
    for start in range(0,len(t),2048):
        v=t[start:start+2048].T.astype(np.int32)
        d,n,h,code=A.apply_padding_words(v[:36],v[36:],layers)
        dist.update(map(int,h))
        target[start:start+len(h)]=np.vstack((d,n)).T
    return target,dict(sorted(dist.items()))
def check(t,want,layers,cap):
    n=len(t);s=g.ExactGateSim(pack(t.T),n,cap-852,852)
    before=s.v.copy();w=[list(range(12*i,12*(i+1))) for i in range(71)]
    f=adapt(s,w[:36],w[36:],layers,cap)
    assert s.v[:852]==pack(want.T)
    assert not s.hmr_targets and not s.hmr_paid
    a=s.t_count();m=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=adapt(s,w[:36],w[36:],layers,cap,True)
    rec=ag.measurement(s,before,phase,ops,m,n,a,s.t_count()-a,after)
    assert f==b and a==sum(f.values())==rec['return_T']
    rec.update(parts=f,cap=cap,total_T=s.t_count(),pending_at_phase=0)
    print('VERIFIED',n,cap,s.peak,s.t_count(),f,s.hmr_checked_lanes,flush=True)
    return rec
def main():
    q='--fast' in sys.argv
    layers=A.build_padding_family()
    x,raw,oracle,support=witness(q)
    del oracle
    t,dist=padded(x,layers)
    assert set(dist)==set(range(36)),dist
    stats=[check(x,t,layers,v) for v in (876,877,880,881,882,889)]
    finish('clip',dict(rows=len(t),source_sha=sha(x),raw_sha=sha(raw),output_sha=sha(t),
        histogram=dist,measurements=stats,adapter_source=digest(LAB/'free_width_arch_24'/'neon_compat'/'check.py')),
        scope='Isolated padding between 71 live words, simulator only. The phase here is a probe.')
if __name__=='__main__':main()
