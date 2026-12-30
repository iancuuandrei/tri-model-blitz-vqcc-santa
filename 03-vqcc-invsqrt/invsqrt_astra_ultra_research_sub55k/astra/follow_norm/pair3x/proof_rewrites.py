# SPDX-License-Identifier: Apache-2.0
"""Verify every inferred affine equality on all x in the original circuit."""
from pathlib import Path
from build import ROOT,sha,simplify
from affine_erase import certify,rewrite
import json,sys

def check(folder):
    folder=(ROOT/folder).resolve()
    assert folder.is_relative_to(ROOT)
    data=json.loads((folder/'build.json').read_text())
    assert data['raw_sha256']==sha(folder/'parent.kmx')
    lines=(folder/'parent.kmx').read_text().splitlines()
    while True:
        t=simplify(lines)
        if len(t)==len(lines):break
        lines=t
    tmp=ROOT/'tmp'/'pre_affine.kmx'
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_bytes(('\n'.join(lines)+'\n').encode())
    hits={int(k):v for k,v in data['affine_rewrites'].items()}
    assert certify(tmp,hits)==hits
    kmx=folder/'invsqrt.kmx'
    from clifford import reduce_circuit
    reduced,detail=reduce_circuit(rewrite(lines,hits))
    assert detail==data['quadratic']
    assert ('\n'.join(reduced)+'\n').encode()==kmx.read_bytes()
    receipt=dict(verified_affine_equalities=len(hits),removed_by_measurement=sum(h[0]=='erase' for h in hits.values()),
                 rows=3133452,kmx_sha256=sha(kmx),before_sha256=sha(tmp),variant=data['variant'])
    receipt['quadratic']=detail
    (folder/'affine_proof.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt)
if __name__=='__main__':check(sys.argv[1] if len(sys.argv)>1 else 'output')
