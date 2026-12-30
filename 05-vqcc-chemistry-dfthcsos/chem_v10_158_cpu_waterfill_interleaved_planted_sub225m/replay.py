# SPDX-License-Identifier: Apache-2.0
from raw156 import *
from schedule import NAMES
import shutil
g.assert_cap()
files=[]
for name in NAMES:
    path=Path('chem')/('base_'+name+'.npz')
    if not path.exists():shutil.copyfile(c/name/'candidate.npz',path)
    assert g.sha256_file(path)==g.sha256_file(c/name/'candidate.npz')
    files.append(path)
for path in sorted(Path('chem').glob('*.npz')):
    if path.name.startswith(('11_','12_')) and path.with_suffix('.json').exists():files.append(path)
def ready(p):
    z=p.with_suffix('.raw.json')
    return z.exists() and json.loads(z.read_text())['sha256']==g.sha256_file(p)
todo=[p for p in files if not ready(p)]
if todo:raw_check.run(todo)
for p in files:
    assert ready(p)
    z=json.loads(p.with_suffix('.raw.json').read_text())
    assert bool(passes_accuracy(z['metrics']))==z['chemistry_pass']
    if not p.stem.startswith('base'):
        stats=json.loads(p.with_suffix('.json').read_text())
        for k in ('error_1','error_2','E_gap','Lambda','lambda_eff'):
            a=z['metrics'][k];b=stats['post'][k]
            assert abs(a-b)<2e-8,(p,k,a,b)
print('COMPLETE',len(files),'new',len(todo),g.peak_rss_bytes())

