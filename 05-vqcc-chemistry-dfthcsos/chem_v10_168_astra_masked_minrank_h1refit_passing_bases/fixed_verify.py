# SPDX-License-Identifier: Apache-2.0
from common import *
for n in sys.argv[1:]:
 f=load(n+'c');assert np.array_equal(f['angle_words'],load(n)['angle_words'])
 recs=[read(Path(n)/f'angle_k_{k}.json') for k in range(15)]
 for k,r in enumerate(recs):
  assert r['sha256']==g.sha256_file(Path(n)/f'angle_k_{k}.kmb') and r['mutations_rejected']>=11
 raw=read(n+'.trackc.json')['post']
 if not raw['pass']:continue
 gc.collect()
 o=verify(Path(n),factorization=n+'c.npz',shots_per_address=64,salt='168-'+n+'c')
 assert all(abs(raw[k]-o['metrics'][k])<1e-10 for k in ('error_1','error_2'))
 dump(n+'c.cert.json',dict(official=o,raw=raw,loaders=recs))
 print(n,o['score'],flush=True)

