# SPDX-License-Identifier: Apache-2.0
from common import *
import re
r=json.loads(Path('results.json').read_text())
assert r['complete_chemistry'] and r['qualified']==[] and r['pending']==[]
assert len(r['verified']['locked'])==3 and len(r['resources']['releases'])==5
assert r['official_score'] is None and not Path('best.zip').exists()
assert not list(Path('compiled_best').iterdir())
assert set(r['verified']['locked'])=={p.stem for p in Path('exports').glob('*.npz')}
missing=[p for p in re.findall(r'\]\(([^)]+)\)',Path('RESULTS.md').read_text(encoding='utf-8')) if not Path(p).is_file()]
assert not missing,missing
for k,z in r['verified']['locked'].items():
    tr=r['verified']['trajectories'][k]
    assert len(tr)==(200 if k=='B1_k3' else 240)
    assert tr[-1]['locked']==sum(x['added'] for x in tr)
    assert max(x['sign_error'] for x in tr)<2e-11
    with np.load(Path('waves',k+'.npz')) as w, np.load(Path('exports',k+'.npz')) as x:
        mask=np.repeat(np.isin(np.arange(15),w['locked']),5)
        assert np.array_equal(w['x'][:,mask]%128,x['angle_words'][:,mask])
        assert z['locked_entries']==mask.sum()*len(w['x'])
        assert x['brot']==7
    a=z['checks'][-1]
    print(k,z['locked_entries'],tr[-1]['locked'],a['e1_mHa'],a['e2_mHa'],a['E_gap'],a['strict_pass'],a['sha256'])
print('waves',len(r['verified']['waves']['checks']),'max delta mHa',max(abs(z['packed_delta_mHa']) for z in r['verified']['waves']['checks'].values()))
print(r['resources']['post_exit_gpu'])
