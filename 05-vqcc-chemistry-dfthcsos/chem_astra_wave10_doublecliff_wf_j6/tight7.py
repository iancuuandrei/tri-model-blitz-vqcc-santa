# SPDX-License-Identifier: Apache-2.0
"""Independent offset tilts on the polished lower-price seven-bit chart."""
from finish import finish
from pathlib import Path
import json
def run():
    out=[]
    for i,mu in enumerate((.21,.115,.045)):
        label='q7off'+str(i)
        Path(label+'.npz').write_bytes(Path('q7relaxed.npz').read_bytes())
        rec=finish(label,mu,rounds=48)
        out.append(rec)
        if rec['error_1']<.01993:break
    best=min(out,key=lambda v:(max(0.,v['error_1']-.01993),v['error_2']))
    Path('q7tight-measured.npz').write_bytes(Path(best['name']+'-measured.npz').read_bytes())
    Path('q7tight-measured.json').write_text(json.dumps(best,indent=2))
    print('chosen',best['name'],best['error_1'],best['error_2'],flush=True)
if __name__=='__main__':run()
