# SPDX-License-Identifier: Apache-2.0
"""Record every exact official evaluation and all projected or provisional states separately."""
import csv,sys,json,hashlib
from pathlib import Path
from common import np,sha,check,save
from orientation import pure,plant,sign_certificate
from v7_tools80 import modes,check_syndromes
from readback import PINS
from assemble83 import prove
def read(p):return json.loads(Path(p).read_text())
def csvfile(name,rows):
    with open(name,'w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader();out.writerows(rows)
def key(p):return p.as_posix().replace('runs/','').replace('candidates/','').replace('/dfthc_math.json','')
def good(a):
    return max(a['error_1'],a['error_2'])<=.020 and a['gap_in_domain'] and a['Lambda']>49 and a['E_gap']>3.914898 and a['lambda_eff']<=46.935
def inspect_grid(q,tree):
    post,_=plant(q,tree)
    safe=sign_certificate(tree)
    from tail83 import extend
    ml=[];bad=[]
    for k in range(15):
        y=post[:,5*k:5*k+5]
        x=post[:,5*k-5:5*k] if k else np.zeros_like(y)
        ml.append(modes(*extend(x,y)))
        bad.append(int(check_syndromes(x,y).any(2).sum()))
    return dict(mixed_at_M16=' '.join(map(str,pure(post))),safe_edges=int(safe.sum()),m=' '.join(str(m) for m,l in ml),L=' '.join(str(l) for m,l in ml),failed_quads_by_batch=' '.join(map(str,bad)))
def build():
    rows=[];cache={};proof_cache=set()
    # Reuse only geometry counters of previously checked, byte-identical files.
    old={}
    if Path('trials.csv').is_file():
        with open('trials.csv',encoding='utf8') as fp:
            for v in csv.DictReader(fp):old[v['sha256']]=v
    for f in sorted(Path('runs').glob('*/**/dfthc_math.json')):
        r=read(f);p=f.parent/'candidate.npz';x=r['official'];y=r['post_sign']
        assert r['input_sha256']==PINS and sha(p)==r['archive_sha256']
        assert r['mixed_at_M16']==[0]*5 and max(r['sign_differences'].values())<2e-9
        assert r['gate']==(good(x) and good(y))
        assert not r['process']['torch_imported'] and r['process']['peak_host_bytes']<500000000
        row=dict(trial=key(f),shape='/'.join(map(str,r['shape'])),passed=r['gate'],
                 e1_mHa=x['error_1']*1000,e2_mHa=x['error_2']*1000,**{k:x[k] for k in ('lambda_eff','Lambda','E_gap','gap_in_domain')},
                 post_e1_mHa=y['error_1']*1000,post_e2_mHa=y['error_2']*1000,
                 **{'post_'+k:y[k] for k in ('lambda_eff','Lambda','E_gap','gap_in_domain')},
                 max_abs_sign_diff=max(r['sign_differences'].values()),archive=p.as_posix(),sha256=sha(p),
                 post_word_hash=r['post_sha256'],reader_pid=r['process']['pid'],peak_rss=r['process']['peak_host_bytes'])
        if r['archive_sha256'] in old:
            prior=old[r['archive_sha256']]
            assert prior['post_word_hash']==r['post_sha256']
            cache[r['post_sha256']]={k:prior[k] for k in ('mixed_at_M16','safe_edges','m','L','failed_quads_by_batch')}
        if r['post_sha256'] not in cache:
            with np.load(p,allow_pickle=False) as z:cache[r['post_sha256']]=inspect_grid(z['angle_words'],z['tree_edges'])
        row.update(cache[r['post_sha256']])
        if r['gate']:
            obj=read(p.with_suffix('.emitted_ccx.json'))
            assert obj['archive_sha256']==sha(p) and obj['post_sha256']==r['post_sha256']
            assert len(obj['loaders'])==15 and obj['lambda_eff']==r['post_sign']['lambda_eff']
            proof_key=(obj['post_sha256'],tuple(t['trace_sha256'] for t in obj['loaders']))
            if proof_key not in proof_cache:
                prove(p)
                proof_cache.add(proof_key)
            assert obj['ccx_pass']==sum(t['ccx'] for t in obj['loaders'])
            assert abs(obj['lambda_eff']*obj['Q']*(2*obj['ccx_pass']+obj['T_nl'])-obj['model_score'])<1.e-6
            row.update(ccx_pass=obj['ccx_pass'],Q=obj['Q'],T_nl=obj['T_nl'],model_score=obj['model_score'],
                       max_loader_qubits=obj['max_loader_qubits'],HMR=sum(t['hmr'] for t in obj['loaders']),
                       address_directions=obj['verified_address_directions'],mutations=obj['mutations_rejected'],
                       receipt=p.with_suffix('.emitted_ccx.json').as_posix())
        rows.append(row)
    csvfile('trials.csv',rows)
    projected=[]
    for g in sorted(Path('runs').glob('*/*/grid/state.json')):
        folder=g.parent.parent
        if not (folder/'report.json').exists():continue
        info=read(folder/'report.json')
        meta=read(folder/'plans.json')
        if not all(k in meta for k in ['L','m','nf']):continue
        projected.append(dict(stage=folder.relative_to('runs').as_posix(),spec=meta['spec'],m=meta['m'],L=meta['L'],nf=meta['nf'],
          initial=info.get('initial_mHa'),two_body=info['e2_mHa'],source=info.get('source','base'),parent_sha256=meta['parent'],
          state_sha256=sha(g),constraints_sha256=sha(folder/'plans.json')))
    csvfile('projections.csv',projected)
    checks=list(map(json.loads,Path('helpers.jsonl').read_text().splitlines()))
    assert not any(c['torch'] for c in checks) and max(c['peak_rss'] for c in checks)<500_000_000
    with open('devices.csv') as f:devices=list(csv.DictReader(f))
    gpu_peak=max(int(d['used_MiB']) for d in devices)
    assert gpu_peak<=4096
    proc=[]
    for log in sorted(Path('.').glob('job_*.log')):
        events=[]
        for line in log.read_text().splitlines():
            if ' {' in line:
                try:events.append(json.loads(line.split(' ',1)[1]))
                except ValueError:pass
        if not events:continue
        first=events[0]
        proc.append(dict(job=log.name,pid=first.get('pid'),arguments=' '.join(first.get('argv',[])),
                         max_reserved_MiB=max(e.get('reserved_peak_MiB',0) for e in events),
                         max_allocated_MiB=max(e.get('allocated_peak_MiB',0) for e in events),
                         max_sample_MiB=max(e.get('smi_MiB',0) for e in events),
                         final_event=events[-1]['tag']))
    assert max(r['max_reserved_MiB'] for r in proc)<=4096
    csvfile('gpu_stages.csv',proc)
    save('results/overview.json',dict(trials=len(rows),passing=sum(r['passed'] for r in rows),projected=len(projected),
        max_sample_MiB=gpu_peak,max_reserved_MiB=max(r['max_reserved_MiB'] for r in proc),
        max_allocated_MiB=max(r['max_allocated_MiB'] for r in proc),peak_helper_rss=max(c['peak_rss'] for c in checks),hashes=PINS))
    check()
if __name__=='__main__':build()

