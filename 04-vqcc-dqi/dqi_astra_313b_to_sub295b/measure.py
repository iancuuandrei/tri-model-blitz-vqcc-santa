# SPDX-License-Identifier: Apache-2.0
"""Move adjacent CCX-target readout up one gate. The fresh mask controls a CZ."""
from lower_exact import D,F,ROOT,p,np
import json
def emit():
    info=json.loads((D/'result.json').read_text())
    source=ROOT/info['source']
    assert p.digest(source)==info['final']
    k=p.K.read(str(source));t=k.op_types
    sites=np.flatnonzero((t[:-1]==0x31)&(t[1:]==0x50))
    other=np.flatnonzero((t&48)==48)
    singles=np.flatnonzero((t&48)==16)
    read=np.flatnonzero(t&64)
    depth=p.K.condition_depth(t)
    edits=[]
    for i in sites:
        if depth[i]:continue
        pos=other.searchsorted(i)
        a,c,q=(k.stream(name)[pos] for name in p.K.STREAMS[:3])
        if k.stream('q0')[singles.searchsorted(i+1)]!=q:continue
        m=k.stream('b0')[read.searchsorted(i+1)]
        edits.append(f'replace {i}:{i+2} => HMR q{q} b{m}; CZ q{a} q{c} if b{m}')
    assert len(edits)==1
    print(edits,flush=True)
    text='\n'.join(edits)+'\n'
    (D/'measure-first.qed').write_text(text)
    dest=ROOT/'dqi.kmb'
    assert not dest.exists()
    p.ED.edit_file(source,text,dest)
    p.ledger(dest,F)
    data=json.loads(dest.with_suffix('.resources.json').read_text())
    assert data['Q']==889 and data['static_T']==info['T']-len(edits)
    p.dump(D/'admission.json',dict(input=info['final'],output=data['sha256'],Q=889,static_T=data['static_T'],edits=edits))
    print('Ready',data['sha256'],flush=True)
if __name__=='__main__':emit()
