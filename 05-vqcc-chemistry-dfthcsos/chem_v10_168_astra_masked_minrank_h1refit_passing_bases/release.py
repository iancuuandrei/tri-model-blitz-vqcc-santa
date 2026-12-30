# SPDX-License-Identifier: Apache-2.0
from common import *
n=sys.argv[1]
f=load(n);f['H1_I']=load('167')['H1_I'];src=Path('167')
assert np.array_equal(f['angle_words'],load('167')['angle_words'])
folder=Path(n);folder.mkdir(exist_ok=True)
np.savez(folder/'submission.npz',**f)
np.save(folder/'tree_edges.npy',f['tree_edges'])
paths=[src/f'angle_k_{k}.kmb' for k in range(15)]
recs=[read(p.with_suffix('.json')) for p in paths]
for p,r in zip(paths,recs):
 assert r['sha256']==g.sha256_file(p) and r['mutations_rejected']>=11 and r['qubits']<=128 and r['z_pow']==0
 assert not any(r[t+'_errors'] for t in ['phase','selection','scratch','word'])
zp=folder/'candidate.zip'
sha=comp.emit_deterministic_zip(zp,folder/'submission.npz',folder/'tree_edges.npy',paths)
with zipfile.ZipFile(zp) as z:z.extractall(folder)
m=h.eval_official_raw_fcidump(f);print(m,flush=True)
gc.collect()
o=verify(folder,shots_per_address=64,salt='168-'+n)
print(o,flush=True)
assert o['status']=='PASS' and m['pass'] and o['resources']['angles_qubits']<=128 and o['metrics']['gap_in_domain'] and o['metrics']['E_gap']>3.914900
assert all(abs(m[k]-o['metrics'][k])<1e-10 for k in ('error_1','error_2'))
dump(n+'.cert.json',dict(official=o,raw=m,loaders=recs,zipsha=sha))
if o['score']<255221641.2722467 and (not Path('best.json').exists() or o['score']<read('best.json')['score']):
 Path('best.zip').write_bytes(zp.read_bytes());assert g.sha256_file('best.zip')==sha
 dump('best.json',dict(name=n,score=o['score'],sha256=sha))
 Path('SHA256SUMS.txt').write_text(''.join(f'{g.sha256_file(p)}  {p.as_posix()}\n' for p in [Path('best.zip'),folder/'submission.npz',folder/'tree_edges.npy',*sorted(folder.glob('*.kmb'))]))


