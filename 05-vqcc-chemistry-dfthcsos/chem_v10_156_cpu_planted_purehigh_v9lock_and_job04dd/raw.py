# SPDX-License-Identifier: Apache-2.0
from common150 import *
from dfthcsos.scoreinfra import reference as ref
p=g.VERIFIER_DIR/'dfthcsos/FeMoCo76o113e.fcidump'
sha=g.sha256_file(p)
assert sha=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
# Preserve exact official parsing and rounding, stop before N^4 expansion.
from inspect import getsource
code=getsource(ref.load_reference).split('    tei = _h2_full_from_lower')[0]
ns=vars(ref).copy()
exec('from __future__ import annotations\n'+code+'    return oei,h2_lower,ecore,num_electrons\n',ns)
oei,Y,core,eta=ns['load_reference'](p)
assert eta==113 and len(oei)==76
ix=np.arange(76)
h=oei.copy()
for j in ix:
 z=np.maximum(ix,j); ij=z*(z+1)//2+np.minimum(ix,j)
 h-=.5*Y[np.ix_(ij,ij)].astype(float)
np.save('chem/eri.npy',Y)
np.savez('chem/raw.npz',h=h,core=core,eta=eta,sha=sha)
g.safe_dump_json('chem/raw.json',dict(sha=sha,eri=g.sha256_file('chem/eri.npy'),source=g.sha256_file(ref.__file__),eta=eta,core=core,peak=g.peak_rss_bytes()))
print('parsed',sha,eta,core,g.peak_rss_bytes())
