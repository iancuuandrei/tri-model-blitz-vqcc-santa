# SPDX-License-Identifier: Apache-2.0
"""Emit concrete full-pass witnesses on passing tables and B0 controls for all trials."""
from working_set import limit_rss,peak_rss
limit_rss(1040)
import sys,os,io,hashlib,time,gzip,json
from pathlib import Path
import numpy as np
from codes92 import n26,pack
import sym85 as s
import sym87 as replay
from leaders import compile_leader_38
from receipt92 import cpu_info,savejson,digest,HERE
def general(x,y):
    # No low-rank assumptions. Keep the two sign bits in their actual physical slots.
    # Per payload axis independently factor the rectangle mod pure rows and columns.
    A=len(x);H=(A+31)//32
    prev,post=pack(x),pack(y)
    d=np.zeros((H,32),dtype=np.int64)
    d.ravel()[:A]=prev^post
    if A%32:d[-1,A%32:]=d[-1,0]^d[0,0]^d[0,A%32:]
    hi=d[:,0].tolist()
    lo=(d[0]^hi[0]).tolist()
    z=d^d[:,:1]^d[:1]^d[0,0]
    terms=[]
    for j in range(5):
        for bit in range(7):
            col=7*j+bit
            axis=1<<col
            vals=z>>col
            if bit==5:axis|=1<<(col+1)
            if bit==6:vals=vals^(z>>(col-1))
            rows=[n26.bits(t) for t in (vals[:,1:].T&1)]
            basis,v,_=n26.factor(rows)
            low=n26.xt([0]+v,len(basis))
            if len(basis)%2:basis.append(0);low.append(0)
            for i in range(0,len(basis),2):
                terms.append((basis[i],low[i],basis[i+1],low[i+1],axis))
    c=n26.Circuit('hmr').build(hi,lo,terms,A)
    rec=n26.record(io.BytesIO(),'full',c,prev,post)
    rec.update(nq=rec['q'],checked=rec['directed'],method='D26 general')
    return c.ops,rec
def leader(q,k):
    x=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5])
    y=q[:,5*k:5*k+5]
    if len(q)==1473:
        g=(q[::8,:5]>>6)^((q[::8,:5]>>5)&1)
        masks=[s.packed(i) for i in g.T]
        for seed in [77,6174,80,81]:
            try:
                ops,v=compile_leader_38(q,k,masks,d_target_list=[16,14,12],seed=seed,n_threads=1)
            except (ValueError,AssertionError):continue
            rec=s.verify_trace(ops,x,y)
            assert v['ccx']==rec['ccx']
            rec.update(method='leader38',seed=seed)
            return ops,rec
    return general(x,y)
def make(path,depth,allrows):
    q=np.load(path)['angle_words']
    folder=path.parent/('full' if allrows else 'leader')
    folder.mkdir(exist_ok=True)
    records=[]
    rec=json.loads((path.parent/'recovery.json').read_text())
    assert digest(path)==rec['table_sha256']
    suff={row['k']:row for row in rec['proof']}
    for k in range(15 if allrows else 1):
        if k in suff:
            row=suff[k]
            ops=json.loads(gzip.decompress((path.parent/row['proof']).read_bytes()))['ops']
            witness=dict(row)
        else:
            ops,witness=leader(q,k)
        src=q[:,5*k-5:5*k] if k else np.zeros_like(q[:,:5])
        dst=q[:,5*k:5*k+5]
        file=folder/f'B{k}.json.gz'
        file.write_bytes(gzip.compress(json.dumps(dict(k=k,ops=ops),separators=(',',':'),default=lambda z:z.item()).encode(),mtime=0))
        ops=json.loads(gzip.decompress(file.read_bytes()))['ops']
        if witness.get('method')=='D26 general' or witness.get('mode')=='hmr':
            ok,_=n26.replay(ops,n26.fixture(pack(src),pack(dst)))
            assert ok=='ok'
        else:
            result=replay.replay(ops,pack(src).tolist(),pack(dst).tolist())
            assert result['ccx']==witness['ccx'] and result['qubits']==witness['nq']
        assert witness['nq']<=128
        witness.update(k=k,proof=file.name,trace_sha256=digest(file))
        records.append(witness)
        print(path.parent.parent.name,k,witness['ccx'],witness['nq'],peak_rss(),flush=True)
    total=sum(r['ccx'] for r in records)
    out=dict(archive_sha256=digest(path),all_rows=allrows,rows=records,ccx=total,max_width=max(r['nq'] for r in records),process=cpu_info())
    savejson(folder/'proof.json',out)
    return total
if __name__=='__main__':
    for name in sys.argv[2:]:
        path=(HERE/'runs'/name/'table.npz').resolve()
        m=json.loads((HERE/'prep'/path.parent.parent.name/'meta.json').read_text())
        print(name,make(path,m['depth'],sys.argv[1]=='all'),flush=True)
