# SPDX-License-Identifier: Apache-2.0
"""Match every freshly emitted file with the admitted immutable digest."""
import sys,json,hashlib
from pathlib import Path
def check(folder,ref):
    folder=Path(folder)
    exp=json.loads(Path(ref+'.proof.json').read_text())
    actual=json.loads(Path(str(folder)+'.proof.json').read_text())
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}
    assert len(hashes)==16
    for a,b in zip(exp['loaders'],actual['loaders'],strict=True):
        assert {k:v for k,v in a.items() if k!='source'}=={k:v for k,v in b.items() if k!='source'}
    receipt=Path(ref+'.receipt.json')
    expected=json.loads(receipt.read_text())['sha256'] if receipt.exists() else json.loads(Path(ref+'.inputs.json').read_text())
    assert hashes==expected,[k for k in hashes if hashes[k]!=expected.get(k)]
    print('MATCH',ref,actual['ccx_per_pass'],'CCX per pass. All 15 circuit files and submission.npz are byte-identical.',flush=True)
    Path(str(folder)+'.rebuild.json').write_text(json.dumps(dict(reference=ref,match=True,count=len(hashes),sha256=hashes),indent=2)+'\n')
if __name__=='__main__':check(*sys.argv[1:])
