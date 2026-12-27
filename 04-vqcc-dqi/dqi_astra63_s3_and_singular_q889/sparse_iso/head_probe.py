# SPDX-License-Identifier: Apache-2.0
"""Read the actual denominator and value around each of the 33 closing multiplications.
No changes to the circuit. kmbsim is the stock C++ source in the archive.
"""
import csv,json,sys,subprocess
from pathlib import Path
import numpy as np
from provision import sha
import test_arithmetic as ta
from gf24_nested_norm import mul24,inverse24
import qhdl_kmb as K
def inspect_circuit(p,st):
    c=K.read(str(p))
    t=c.op_types
    row=next(x for x in st['stages'] if x['stage']=='synthesis_return')
    a,z=row['start'],row['stop']
    charge=np.nonzero((t[a:z]&48)==48)[0]+a
    at=np.nonzero((t[a:z]&48)==32)[0]+a
    base=int(np.count_nonzero((t[:a]&48)==32))
    left,right=[c.stream(n)[base:base+len(at)] for n in ('qq0','qq1')]
    def wire(i):
        j=at.searchsorted(i)
        assert at[j]==i
        return int(left[j]),int(right[j])
    sites=[];k=0
    for i in range(33):
        gate,final,trace=map(int,(charge[k],charge[k+98],charge[k+336]))
        u=next(j for j in range(final+1,final+400) if t[j]==K.SWAP and (t[j:j+24]==K.SWAP).all())
        src=[wire(j) for j in range(u-12,u)]
        assert len(set(q for pair in src for q in pair))==24
        swaps=[wire(j) for j in range(u,u+24)]
        value=[q[0] for q in swaps]
        assert value==list(range(24*i,24*i+24)),(i,value,swaps)
        v=next(j for j in range(gate-12,gate-256,-1) if np.array_equal(t[j:j+12],t[u-12:u]) and [wire(h) for h in range(j,j+12)]==src)
        source=[x[1] for x in src]+[x[0] for x in src]
        sites.append((v,trace,source,value))
        k+=340+42*(34-i)
    assert k==len(charge)
    return sites
def main():
    low=json.loads(Path('stack/lowering.json').read_text())
    p=Path(low['selected'])
    st=json.loads(p.with_suffix('.resources.json').read_text())
    assert st['sha256']==sha(p)==low['sha256']
    sites=inspect_circuit(p,st)
    ids=[v for site in sites for v in site[:2]]
    assert sorted(ids)==ids
    src=Path('tmp/fixed-weights.bin')
    snap=Path('tmp/head-snap.bin')
    sim=Path(sys.argv[1]).resolve()
    print('Bound 33 adjoint, swap and trace regions',flush=True)
    job=subprocess.run([str(sim),'snap',str(p),str(src),str(snap),','.join(map(str,ids))],capture_output=True,check=True,text=True)
    stats=json.loads(job.stdout)
    assert stats['value_errors']==stats['phase_errors']==0 and stats['shots']==4608
    q=np.memmap(snap,mode='r',dtype='uint8',offset=12,shape=(18,66,889,32))
    def read(i,wires):
        return np.unpackbits(q[:,i,wires],axis=-1,bitorder='little').transpose(0,2,1).reshape(-1,24).astype('int64') @ (1<<np.arange(24))
    rows=[];prev=None;wit=None
    for i,(before,after,s,v) in enumerate(sites):
        den=read(2*i,s); val=read(2*i,v); head=read(2*i+1,v)
        assert np.array_equal(den,read(2*i+1,s))
        expect=np.fromiter((mul24(int(a),inverse24(int(b))) for a,b in zip(val,den)),dtype='int64')
        assert np.array_equal(expect,head),(i,np.count_nonzero(expect!=head))
        if i%2==0 and i>0:
            live=(prev!=0)&(den!=0)
            changed=int(np.sum(live&(prev!=den)))
            dual=int(live.sum())
        else:dual=changed=0
        if wit is None:
            ix=int(np.flatnonzero((val!=head)&(den>=4096)&(head>0))[0])
            wit=dict(slot=i,weight=18+ix//256,lane=ix%256,s=int(den[ix]),y=int(val[ix]),p=int(head[ix]))
        rows.append(dict(slot=i,begin=before,trace=after,checks=len(den),denominator_zero=int((den==0).sum()),
            non_base_pivots=int((den>=4096).sum()),phase_only_wrong_head=int((val!=head).sum()),
            nonzero_same_root_pairs=dual,different_adjacent_pivots=changed))
        prev=den
    keys=list(rows[0])[3:]
    data=dict(sha256=st['sha256'],kmbsim_sha256=sha(sim),input_sha256=sha(src),snapshot_sha256=sha(snap),smoke=stats,
              totals={k:sum(r[k] for r in rows) for k in keys},witness=wit,sites=rows)
    out=Path('receipts')/low['sha256'][:16]
    (out/'head_probe.json').write_text(json.dumps(data,indent=2)+'\n')
    with (out/'head_probe.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(data['totals'],wit)
if __name__=='__main__':main()
