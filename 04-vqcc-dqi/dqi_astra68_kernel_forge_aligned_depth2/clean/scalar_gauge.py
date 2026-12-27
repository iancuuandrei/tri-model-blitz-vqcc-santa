# SPDX-License-Identifier: Apache-2.0
"""Can a base-field gauge or single scalar make a pair of observed pivots agree?"""
from pathlib import Path
import numpy as np
import sys,json
import kickmix as km
from provision import sha
F=km.GF2Field(12)
def collinear(x,y):
    # For nonzero extension elements, the ratio lies in the base field iff this determinant vanishes.
    return F.mul(int(x)&4095,int(y)>>12)==F.mul(int(y)&4095,int(x)>>12)
p=Path(sys.argv[1])
digest=json.loads((p/'stack/lowering.json').read_text())['sha256']
base=p/'receipts'/digest[:16]
report=json.loads((base/'head_probe.json').read_text())
snap=p/'tmp/head-snap.bin'
assert sha(snap)==report['snapshot_sha256']
q=np.memmap(snap,mode='r',dtype='uint8',offset=12,shape=(18,66,889,32))
def read(i,wires):
    return np.unpackbits(q[:,i,wires],axis=-1,bitorder='little').transpose(0,2,1).reshape(-1,24).astype('int64') @ (1<<np.arange(24))
# Infer the 24 source wires from the two alternating terminal groups. Verify the entire extraction
# against the recorded counts. The scan does not change the qubit assignment.
sys.path.insert(0,str(p.resolve()))
import head_probe
circuit=p/json.loads((p/'stack/lowering.json').read_text())['selected']
sites=head_probe.inspect_circuit(circuit,json.loads(circuit.with_suffix('.resources.json').read_text()))
rows=[]
for i,(before,after,s,v) in enumerate(sites):
    den,y,head=read(2*i,s),read(2*i,v),read(2*i+1,v)
    assert (den==0).sum()==report['sites'][i]['denominator_zero']
    assert (den>=4096).sum()==report['sites'][i]['non_base_pivots']
    eligible=(y!=0)&(head!=0)&(den!=0)
    # P = Y / s. If P and Y are nonzero, a nonzero GF4096 factor carries Y to P only when s is a base element.
    aligned=sum(collinear(a,b) for a,b in zip(y[eligible],head[eligible]))
    assert aligned==int(((den<4096)&eligible).sum())
    repeated=matching=0
    if i and i%2==0:
        both=(den!=0)&(prev!=0)
        repeated=int(both.sum())
        matching=sum(collinear(a,b) for a,b in zip(prev[both],den[both]))
    rows.append(dict(slot=i,nonzero_outputs=int(eligible.sum()),by_scalar=aligned,both_nonzero=repeated,adjacent_by_scalar=matching))
    prev=den
out=dict(sha256=digest,snapshot_sha256=report['snapshot_sha256'],total={k:sum(r[k] for r in rows) for k in rows[0] if k!='slot'},slots=rows)
(base/'scalar_gauge.json').write_text(json.dumps(out,indent=2)+'\n')
print(digest,out['total'])
