# SPDX-License-Identifier: Apache-2.0
"""Generate rank-aware numerical ledgers from the pinned 96 schedule."""
from working_set import limit_rss
limit_rss(1038)
from pathlib import Path
import json, hashlib
pins=json.loads(Path('import98.json').read_text())['code']
def write(name,changes):
    p=Path(name+'96.py')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==pins[p.name]
    src=p.read_text()
    for a,b in changes:
        assert a in src,a
        src=src.replace(a,b)
    Path(name+'98.py').write_text('# Astra 98. Two shapes, same physical schedule. Changes in locks98.py.\n'+src)
write('lock',[
 ('counts=batches(104775,1)','counts=batches(th.size,1)'),
 ("if mode=='early': counts=early_schedule()", "if mode=='early':\n            assert w.shape==(11,127,37)\n            counts=early_schedule()"),
 ("assert w.shape==(11,127,37) and len(set(counts))==len(counts) and counts[-1]==th.size==104775","assert w.shape in ((11,127,37),(9,127,48)) and len(set(counts))==len(counts) and counts[-1]==th.size"),
 ("states.read(HERE/'runs/start77')","states.read(HERE/'runs'/('start137' if len(w)==11 else 'start9'))"),
 ("if count==104775:key='final'","if count==th.size:key='final'"),
 ("elif mode in ('baseline','early') and count in points:key='n'+str(count)","elif mode in ('baseline','early') and (count in points or (len(w)==9 and j in [60,120,180,240,270])):key='n'+str(count)")])
write('ledger',[
 ("assert digest(path/'edges.npy')=='51e0d20210d29365cf54f0c53af15bee0e3126d374e6dcf6e32fe310d4c40999'","assert digest(path/'edges.npy')=={11:'51e0d20210d29365cf54f0c53af15bee0e3126d374e6dcf6e32fe310d4c40999',9:'9f5251b3d448b3882ef706bee075bb4b54523029e894496eb717a03c8374eaa8'}[len(w)]"),
 ("planted_shift(1473)","planted_shift(len(q))"),
 ("np.arange(1397).reshape(11,127)","np.arange(len(u)).reshape(*w.shape[:2])"),
 ("'probe':['probe_k137','probe_k137reset','probe_k137flat','probe_k147flat']","'probe':['probe_k227','probe_k227reset']")])
write('vectors',[
 ("('start77','depth/k92','depth/k107','depth/k122','depth/k127','depth/k137','depth/k137reset','depth/k137flat','depth/k147flat')","['start137','start9']+[str(fp.parent.relative_to(HERE/'runs')) for fp in sorted((HERE/'runs').glob('depth*/k*/corrected.npz'))]"),
 ("('SHL320_deep','SHL1280_early','probe_k137','probe_k137reset','probe_k137flat','probe_k147flat','relock2','focus')","sorted(f.parent.name for f in (HERE/'runs').glob('*/grid.npz'))"),
 ("np.arange(1397).reshape(11,127)","np.arange(len(u)).reshape(*w.shape[:2])"),
 ("raw_vectors96.json","raw_vectors98.json")])
