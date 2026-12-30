# SPDX-License-Identifier: Apache-2.0
"""Complete every passing candidate's receipt. Cache only byte-identical transitions."""
from common import *
from certify import verify_release
from emit import measure
from orientation import plant,pure
from readback import PINS
def iterate():
    for receipt in sorted(HERE.glob('runs/*/**/dfthc_math.json')):
        rec=json.loads(receipt.read_text())
        p=receipt.parent/'candidate.npz'
        assert rec['input_sha256']==PINS and sha(p)==rec['archive_sha256']
        assert rec['mixed_at_M16']==[0]*5 and rec['post_sign']
        assert rec['process']['peak_host_bytes']<500000000 and not rec['process']['torch_imported']
        if not rec['gate']:continue
        parent=receipt.parent.parent.parent
        choice=receipt.parent/'used.json'
        if not choice.exists():choice=parent/'plans.json'
        if choice.exists():
            meta=json.loads(choice.read_text())
            if meta.get('plans'):
                from parallel_fit import rederive
                meta=rederive(p,meta)
            save(p.with_suffix('.constraints.json'),meta)
        verify_release(p,rec=rec)
        f=p.with_suffix('.emitted_ccx.json')
        if not f.exists() or any(sha(t["trace"])!=t["trace_sha256"] for t in json.loads(f.read_text())["loaders"]):measure(p)
        obj=json.loads(f.read_text())
        assert obj['archive_sha256']==sha(p) and len(obj['loaders'])==15
        yield p,rec,obj

if __name__=='__main__':
    rows=list(iterate())
    print('admitted',len(rows))
    check()

