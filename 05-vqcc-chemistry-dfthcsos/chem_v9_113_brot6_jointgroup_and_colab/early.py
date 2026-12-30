# SPDX-License-Identifier: Apache-2.0
from exchange import *
controls={}
for r in (36,28,24):
    name=f'joint_{r}_init'
    e,q,w=read(name)
    u=decode(e,q)
    z=two(u)
    z.update(file=name+'.npz',psd_mHa=replay(u,w),sha256=sha(name+'.npz'),peak=peak())
    controls[str(r)]=z
    print(r,z,flush=True)
Path('early.json').write_text(json.dumps(controls,indent=2))

