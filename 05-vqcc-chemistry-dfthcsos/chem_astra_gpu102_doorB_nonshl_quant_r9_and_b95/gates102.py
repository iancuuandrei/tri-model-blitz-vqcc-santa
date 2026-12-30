# SPDX-License-Identifier: Apache-2.0
"""Decisions use only exact CPU scores. Every promotion invalidates the ordinary no-promotion path."""
from working_set import limit_rss
limit_rss(884)
from pathlib import Path
import json,sys,hashlib
D=Path(__file__).resolve().parent
def read(f):return json.loads(Path(f).read_text(encoding='utf-8'))
def sha(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def assess(complete=False):
    pin=read(D/'pins.json')['inputs']
    baseline=1000*pin['shl9.npz']['official']['error_2']
    names=['A_unif','A_weight','A_focus','B_ste','C_A','C_B','C_shlCPU','D_cpu','C_Dcpu','C_shl','D_admm','C_D']
    records={}
    for name in names:
        f=D/'runs'/name/'cpu.json'
        if not f.exists():
            if complete:raise RuntimeError('Missing raw endpoint '+name)
            continue
        r=read(f)
        assert r['reference_reparsed'] and r['sha256']==sha(f.with_name('table.npz'))
        assert r['shape']==[9,127,48] and r['brot']==7
        a=r['official']
        if f.with_name('onecheck.json').exists():
            v=read(f.with_name('onecheck.json'))
            assert v['base']==r['sha256'] and v['sha256']==sha(f.with_name('onecheck.npz'))
            if v['official']['error_1']<a['error_1']:
                a=v['official']
                r=v
        e1,e2=1000*a['error_1'],1000*a['error_2']
        records[name]=dict(e1_mHa=e1,e2_mHa=e2,sha256=r['sha256'],gain_mHa=baseline-e2,
             transfer=baseline-e2>=1.,follower=bool(r['passes'] and e2<20.),passes=r['passes'])
    best=min(records,key=lambda k:records[k]['e2_mHa'])
    return dict(baseline_mHa=baseline,threshold_mHa=baseline-1.,winner=best,results=records,
        transfer=any(v['transfer'] for v in records.values()),follower=any(v['follower'] for v in records.values()),
        all_endpoints=len(records)==len(names))
def decision():
    path=D/'runs/B95/k100/cpu.json'
    if not path.exists():return None
    r=read(path)
    assert r['steps']==100000 and r['reference_reparsed'] and r['state_sha256']==sha(path.with_name('state.json'))
    e=r['e_c_mHa']
    return dict(e_c_mHa=e,pass_gate=e<=12.10,hard_kill=e>12.30,decision='GO' if e<=12.10 else 'NO-GO' if e>12.30 else 'INDETERMINATE',state_sha256=r['state_sha256'])
if __name__=='__main__':
    rec=assess('--complete' in sys.argv)
    rec['B95']=decision()
    print(json.dumps(rec,indent=2))
    if '--complete' in sys.argv:
        (D/'gates.json').write_text(json.dumps(rec,indent=2)+'\n')
        if rec['transfer'] or rec['follower']:sys.exit(2)

