# SPDX-License-Identifier: Apache-2.0
"""Fresh standalone replay. No compiler outputs or launcher dependency."""
import guard143 as g
g.setup_apache_paths()
import numpy as np,zipfile,sys,json,os
from pathlib import Path
from dfthcsos import verify as official
from dfthcsos.scoreinfra import reference as ref
import rss144
rss144.refresh()
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
for k,pin in json.loads(Path('official_pins.json').read_text()).items():
    assert g.sha256_file(g.VERIFIER_DIR/'dfthcsos'/k)==pin
archive=Path('best.zip')
meta=json.loads(Path('receipts/best.json').read_text())
assert meta['sha256']==g.sha256_file(archive)
expected={f'angle_k_{k}.kmb' for k in range(15)}|{'LICENSE','NOTICE','tree_edges.npy','submission.npz'}
folder=Path('independent')/meta['sha256'][:12]
folder.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and len(z.namelist())==19 and set(z.namelist())==expected
    for name in sorted(expected):
        raw=z.read(name)
        assert meta['members'][name]==g.sha256_bytes(raw)
        (folder/name).write_bytes(raw)
assert {p.name for p in folder.iterdir()}==expected
with np.load(folder/'submission.npz',allow_pickle=False) as z:
    assert np.array_equal(z['tree_edges'],np.load(folder/'tree_edges.npy',allow_pickle=False))
res=official.verify(folder,tree_edges=folder/'tree_edges.npy',format='kmb',shots_per_address=64,salt='')
orig=json.loads(Path('receipts',meta['name']+'.official.json').read_text())
assert all(res[k]==orig[k] for k in ('score','verified_shots','status','submission_sha256','metrics','resources'))
assert res['status']=='PASS' and res['score']==meta['score']<255449772.34824422
proof=dict(result=res,sha256=meta['sha256'],member_count=19,peak_rss=g.peak_rss_bytes(),official_verifier=g.sha256_file(official.__file__),pinned_fcidump=g.sha256_file(ref.check_fcidump()),status='VERIFIED')
g.safe_dump_json('receipts/archive_'+meta['name']+'.json',proof)
print('VERIFIED',res['score'],meta['sha256'],proof['peak_rss'],flush=True)

