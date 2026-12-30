# SPDX-License-Identifier: Apache-2.0
"""No GPU imports. Exercise parent CLI with a stub only at subprocess.call."""
import sys
sys.argv.append('--cpu')
import job_04de_v10_a100_gl13_k1024_k512_sub190m as j
import json,threading,hashlib,ast,symtable,builtins
from pathlib import Path
import numpy as np
root=j.ROOT
text=j.SCRIPT.read_text()
tab=symtable.symtable(text,str(j.SCRIPT),'exec')
def globals_used(t):
    used={s.get_name() for s in t.get_symbols() if s.is_referenced() and s.is_global()}
    for child in t.get_children():used.update(globals_used(child))
    return used
unbound=globals_used(tab)-set(tab.get_identifiers())-set(dir(builtins))
assert not unbound,unbound
assert j.budgets(512)==(300,2100) and j.budgets(1024)==(2400,300)
assert j.BETA==3.e-7 and j.GATE==21.0
assert j.WAVES==(('K1024_13_127_32','K1024_14_95_29','K512_60_127_7'),)
kick=json.loads((root/'kickmix_verify_gl_wrappers.json').read_text())
search=json.loads((root/'mask_search.json').read_text())
layout_info={}
for l in kick['layouts']:
    tag='K1024_'+'_'.join(map(str,l['shape']))
    K,shape,idx=j.layout(tag)
    assert l['mask']==search[str(shape[0])]['best']['mask']
    assert [list(t) for t in j.gl_ops(K,len(idx))]==[x[1:] for x in l['pre']]
    for name in ['dense','followers']:
        with np.load(root/'kmb'/f'A{len(idx)}_{name}.npz',allow_pickle=False) as t:
            assert np.array_equal(idx,t['ids']) and np.array_equal(t['sequence'],l[name]['sequence'])
            w=t['words']
            q=w[idx]
            j.check_gather(w,idx,q)
        o=l[name]['official']
        assert hashlib.sha256(q.tobytes()).hexdigest()==o['words_sha256']
        assert all(r['sha256']==j.digest(root/'kmb'/f'A{len(idx)}_{i}.kmb') for r,i in zip(o['records'],l[name]['sequence'],strict=True))
        assert o['verified'] and sum(b['repeats'] for b in o['batches'])==64
        assert o['max_qubits']<=128 and not any(o[k] for k in ('word_errors','phase_errors','selection_errors','scratch_errors','z_pow','total_ccz_if'))
    rng=np.random.default_rng(len(idx))
    d=rng.standard_normal((K,76));d/=np.linalg.norm(d,axis=1,keepdims=True)
    W=rng.standard_normal(shape)
    U=j.physical(d,W,idx)
    D,W1=j.merge(K,idx,U,W)
    delta=float(np.max(np.abs(1-np.abs(np.sum(U*j.physical(D,W1,idx),axis=-1)))))
    assert delta<1e-12
    before=j.physical(D,W1,idx)
    D[idx[:76]]=np.roll(D[idx[:76]],1,axis=0)
    assert np.array_equal(j.physical(D,W1,idx),before)
    layout_info[tag]=dict(merge_projector_delta=delta,h2_unchanged=True,official_gather_equal=True)
backup=root/'queue_test'/'backup'
sandbox=root/'queue_test'
barrier=threading.Barrier(3)
calls=[]
real_queue=j.queue
def stub(cmd,cwd):
    assert Path(cwd)==sandbox and cmd[4]=='--worker' and cmd[6:]==['--backup',str(backup)]
    tag=cmd[5]
    assert tag in j.TASKS
    calls.append(cmd)
    p=sandbox/'runs'/j.JOB/tag
    p.mkdir(parents=True,exist_ok=True)
    barrier.wait(timeout=20)
    j.dump(p/'result.json',dict(tag=tag,status='stub',e_c_pinned_mHa=18.0))
    return 0
def queue(workers,dst):
    assert dst==backup and workers==3
    j.ROOT=sandbox
    try:real_queue(workers,dst)
    finally:j.ROOT=root
j.queue=queue
j.subprocess.call=stub
argv=sys.argv
try:
    sys.argv=[str(j.SCRIPT),'--backup',str(backup),'--unknown-runner-option','yes']
    j.main()
finally:sys.argv=argv
assert sorted(cmd[5] for cmd in calls)==sorted(j.TASKS)
p=backup/j.JOB/'summary.json'
assert j.digest(p)==j.digest(sandbox/'runs'/j.JOB/'summary.json')
assert len(json.loads(p.read_text())['tasks'])==3 and not list(backup.rglob('*.syncing'))
assert not {'torch','cupy','cuda'}.intersection(sys.modules)
j.dump(root/'integration_results.json',dict(script_sha256=j.digest(j.SCRIPT),layout=layout_info,
    child_commands=sorted(calls),unknown_runner_option_accepted=True,backup_forwarded=True,
    mock_subprocess=True,wave_barrier=3,mirror_digest=j.digest(p),memory=j.memory()))
print('INTEGRATION PASS',j.memory())

