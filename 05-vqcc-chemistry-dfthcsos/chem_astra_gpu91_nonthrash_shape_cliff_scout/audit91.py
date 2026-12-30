# SPDX-License-Identifier: Apache-2.0
"""Validate the CPU records, hashes, adaptive decisions, resources and serial execution record."""
import sys,os,math,csv,json
from pathlib import Path
from working_set import limit_rss,peak_rss
limit_rss(400)
from ledger91 import collect,HERE,digest,states,cp
import numpy as np
def validate_rows(rows):
    assert len({r['receipt'] for r in rows})==len(rows)>0
    for r in rows:
        path=HERE/r['path']
        c=json.loads((path/'cpu.json').read_text())
        assert c['process']['script_sha256']==digest(HERE/'check91.py')
        z=states.read(path)
        v=states.read(path/'corrected')
        u,w,t=z['u'],z['w'],z['tie']
        assert w.shape==tuple(c['shape']) and t.shape==w.shape[:2]
        assert np.array_equal(u,v['u']) and np.array_equal(t,np.arange(len(u)).reshape(t.shape))
        assert np.allclose(v['one']@v['one'].T,np.eye(76),atol=2e-13,rtol=0.)
        assert np.max(abs(np.linalg.norm(u,axis=1)-1))<2e-12
        model=cp.SpinFreeData_V1(r['R'],r['B'],r['C'],76,10,7)
        a,b=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
        persist=35+a['persistent']+b['persistent']
        temp=max(a['temporary'],b['temporary'])
        assert persist+max(temp,128-35-(r['A']-1).bit_length())==r['Q']
        assert temp>=128-35-(r['A']-1).bit_length()
        assert r['T_nl']==model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations()
        for field,target in [('b243',243000000),('b200',200000000),('b243730',243730000),('b243995920',243995920)]:
            n=r[field]
            assert r['lambda_eff']*(r['T_nl']+2*n)*r['Q']<target<=r['lambda_eff']*(r['T_nl']+2*n+2)*r['Q']
        assert math.isclose(r['projected_score'],r['Q']*r['lambda_eff']*(r['T_nl']+7634*r['H16']/93),rel_tol=1e-14)
        assert r['e1_mHa']<1e-7 and r['e2_mHa']==r['e_c_mHa'] and r['gap_in_domain']
def validate_run(rows,summary):
    samples=list(csv.DictReader((HERE/'gpu_samples.csv').open()))
    active=None
    peaks=[]
    completed=[]
    for rec in samples:
        v=int(rec['MiB'])
        assert 0<=v<=2560
        peaks.append(v)
        if rec['phase']=='before':
            assert not v and active is None
            active=rec['job']
        else:
            assert rec['job']==active
            if rec['phase']=='after' and not v: completed.append(active); active=None
    assert active is None and set(completed)==set(summary)
    for name in completed:
        info=summary[name]
        lines=[json.loads(line) for line in (HERE/'runs'/name/'events.jsonl').read_text().splitlines()]
        assert lines[0]['tag']=='start' and lines[-1]['tag']=='clear' and lines[-1]['reserved_MiB']<=1960
        assert lines[0]['shape']==info['shape']
        assert all(digest(HERE/k)==h for k,h in lines[0]['sources'].items())
        assert all(z['peak_host_bytes']<1.3*1024**3 and z['reserved_peak_MiB']<=1960 for z in lines)
        assert [z['steps'] for z in lines if z['tag'] in ('psd_init','warm')]==[600,7600]
        assert len([z for z in lines if z['tag']=='gradient_check' and z['relative']<=.005])==2
        peaks.extend(int(z['smi_MiB']) for z in lines if 'smi_MiB' in z)
        snapshots=[z for z in lines if z['tag']=='snapshot']
        checked=[z for z in lines if z['tag']=='checked']
        assert len(snapshots)==len(checked)==len(info['checkpoints'])
        for a,b,folder in zip(snapshots,checked,info['checkpoints']):
            path=HERE/folder
            v=json.loads((path/'cpu.json').read_text())
            assert a['step']==b['step']==v['steps'] and a['state_sha256']==v['state_sha256']
            assert b['receipt']==digest(path/'cpu.json') and b['reader_pid']==v['process']['pid']!=lines[0]['pid']
    return dict(sampled_gpu_peak_MiB=max(peaks),sample_count=len(peaks),
                allocator_peak_MiB=max(x['allocator_peak_MiB'] for x in summary.values()),
                gpu_worker_peak_host_bytes=max(x['peak_host_bytes'] for x in summary.values()),
                cpu_reader_peak_host_bytes=max(r['cpu_peak_bytes'] for r in rows),
                drained_after_every_shape=True,serial_jobs=completed,
                post_empty_cache_reserved_MiB={n:json.loads((HERE/'runs'/n/'events.jsonl').read_text().splitlines()[-1])['reserved_MiB'] for n in completed})
if __name__=='__main__':
    partial='--partial' in sys.argv
    rows,summary,ranked=collect(not partial)
    validate_rows(rows)
    print('Verified artifact integrity and budget boundaries for',len(rows),'checkpoints')
    if not partial:
        record=validate_run(rows,summary)
        print(record)
        print('Admission',[(x['shape'],x['e_c_mHa']) for x in ranked])
    assert 'torch' not in sys.modules and peak_rss()<1.3*1024**3

