# SPDX-License-Identifier: Apache-2.0
from common150 import *
from dfthcsos.scoreinfra import reference as ref,dfthc_math as dm
from dfthcsos.verify import native_inputs,passes_accuracy
assert ref.FCIDUMP_SHA256=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
reference=ref.load_reference(ref.check_fcidump())
print('loaded official reference',g.peak_rss_bytes())
receipt={}
for name in sys.argv[1:]:
 path=c/('11_127_'+name)/'candidate.npz' if name in ['35','37'] else b/'release/submission.npz' if name=='148' else Path('chem/'+name+'.npz')
 f=dict(np.load(path))
 params=ref.load_factorization(path)
 params.update(ref.load_fixed_shifts())
 z=dm.evaluate_dfthc_angle_words(f['angle_words'],*native_inputs(params),reference,brot=7,tree_edges=f['tree_edges'],energy_upper=ref.UPPER_ENERGY)
 z['pass']=bool(passes_accuracy(z))
 z['peak']=g.peak_rss_bytes();z['file_sha256']=g.sha256_file(path)
 receipt[name]=z
 print(name,z,flush=True)
 g.safe_dump_json('chem/oracle_'+sys.argv[1]+'.json',receipt)
