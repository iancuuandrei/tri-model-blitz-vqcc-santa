# SPDX-License-Identifier: Apache-2.0
from common import *
import ast
from dfthcsos.verify import load_fixed_shifts
folder=Path('167p')
f=dict(np.load(folder/'submission.npz'));f.update(load_fixed_shifts())
m=h.eval_official_raw_fcidump(f)
o=ast.literal_eval(Path('release.log').read_text().splitlines()[1])
assert o['status']=='PASS' and m['pass'] and np.array_equal(f['angle_words'],load('167')['angle_words'])
for k in ('error_1','error_2','E_gap'):assert abs(m[k]-o['metrics'][k])<1e-10
recs=read('167.cert.json')['loaders']
for k,r in enumerate(recs):assert g.sha256_file(folder/f'angle_k_{k}.kmb')==r['sha256']
dump('167p.cert.json',dict(official=o,raw=m,loaders=recs,note='Raw replay corrected to use official fixed shifts. Official receipt from release.log.'))
print(m)

