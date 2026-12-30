# SPDX-License-Identifier: Apache-2.0
"""No Torch, GPU queries or molecular parse."""
import os,sys,ctypes,tempfile,ast,json
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and __debug__
from v8_utils import ROOT,waves,check_inputs,sha,snapshot,restore,np
from sync_v8 import Journal
import colab_run_v8 as runner
for p in ROOT.rglob('*.py'):
    compile(p.read_bytes(),str(p),'exec')
for p in ROOT.glob('*.cpp'):
    name='bank_solver82_v2' if p.stem=='bank_solver82' else p.stem
    ctypes.CDLL(str(ROOT/(name+('.dll' if os.name=='nt' else '.so'))))
import batch96,polish96,jointfit96,leader96,ledger96,endgame96,evaluate95,one96,lambda96,unit96
from receipt92 import checkenv
from working_set import peak_rss
checkenv()
check_inputs(cold_only=True)
assert len([x for x in runner.ARMS if x.endswith(('s966','s2026'))])==12
assert [len(list(runner.plan(m))) for m in runner.MODES]==[1,4,3]
for size in [104775,95250,85725]:
    for d,w in [(1280,984),(2560,1968)]:
        a=waves(size,d)
        assert a[-1]==size and a[w-1]==11182 and len(a)==w+160 and min(np.diff(a))>0
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)
    d=path/'test';t=path/'start';u=path/'restore'
    j=Journal(d,t)
    f=Path('runs/a/s000100')
    snapshot(t/f,dict(steps=100),x=np.arange(4))
    j.sync(active=True)
    (t/'RESULTS.md').write_text('test')
    j.sync()
    Journal(d,u).restore()
    assert np.array_equal(restore(u/f)[1]['x'],np.arange(4))
    assert (u/'RESULTS.md').read_text()=='test'
assert 'torch' not in sys.modules
print('CPU smoke passed',len(list(ROOT.glob('*.cpp'))),'libraries, peak RSS MiB',peak_rss()/2**20)
