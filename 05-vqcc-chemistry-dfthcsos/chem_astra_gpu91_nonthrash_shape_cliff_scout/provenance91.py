# SPDX-License-Identifier: Apache-2.0
"""Pin the exact solver inputs and read-only files used. Never scan reference directories."""
from working_set import limit_rss
limit_rss(400)
from readback import digest,PINS,dm,ref,HERE,OFFICIAL,os,sys,json
from costs90 import cp
import numpy as np,scipy,importlib.metadata
def create():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    official=dict(FCIDUMP=ref.PACKAGED_FCIDUMP,shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,reference=ref.__file__,
                  costs=cp.__file__,verifier=OFFICIAL/'verify.py')
    hashes={k:digest(f) for k,f in official.items()}
    for k,v in PINS.items():assert hashes[k]==v
    assert hashes['costs']=='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'
    schema=HERE.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json'
    assert digest(schema)=='d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6'
    pilot=HERE.parent/'chem_astra_gpu90_r10_r9_leafcure'
    files='apex.py cholesky.py fcicache90.py working_set.py readback.py physics.py states.py LICENSE NOTICE costs90.py'.split()
    out=dict(official={k:dict(path=str(v),sha256=hashes[k]) for k,v in official.items()},schema_sha256=digest(schema),
        solver_source=dict(folder=pilot.name,original={k:digest(pilot/k) for k in files},local={k:digest(HERE/k) for k in files}),
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,torch=importlib.metadata.version('torch'),
                     platform=sys.platform),initialization='official ref.load_reference(ref.check_fcidump())',cache=json.loads((HERE/'fci_cache/receipt.json').read_text()))
    return out
if __name__=='__main__':
    data=create()
    path=HERE/'provenance91.json'
    if path.exists(): assert data==json.loads(path.read_text())
    else:path.write_text(json.dumps(data,indent=2)+'\n')
    print('Provenance OK',data['runtime'])
