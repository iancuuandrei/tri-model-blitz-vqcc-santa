# SPDX-License-Identifier: Apache-2.0
"""Audit the immutable compiler identity, salts, score inputs and samples. Package evidence."""
from pathlib import Path
import math,hashlib,statistics,json,csv,shutil,zipfile,sys
D=Path('04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap')
root=Path(__file__).parent.resolve()
ev=root/'evidence'
build=root/'release'/D
out=build/'receipts/candidate'
REF=ev/'reference'
salts=['','fusion-proof-A','fusion-proof-B','fusion-proof-C','fusion-proof-D']
def load(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def pack(p,key):
    if not p.is_file():raise FileNotFoundError(p)
    dest=ev/key
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,dest)
def main():
    report=load(root/'rebuild.json')
    ref=load(REF/'scoring.json')
    sample=ref['examples'][0]['score']*ref['examples'][0]['ratio_vs_archived_sample']
    old=load(REF/'neon8.official-default.json')
    oldr=load(REF/'neon8.resources.json')
    assert old['circuit_sha256']==oldr['sha256']
    control=load(REF/'combined-control.resources.json')
    fields=['status','num_qubits','verified_shots','value_errors','phase_errors','toffoli_count','max_toffoli_count','repetition_factor','score','circuit_sha256']
    info=load(build/'stack/local/first.resources.json')
    h=report['release']['sha256']
    assert report['recheck']['sha256']==h==info['sha256']==(root/'release/expected.sha256').read_text().strip()
    assert report['source_archive']==sha(root/'source.zip')
    guarded=build/'receipts/guarded'
    retry_draws=[i for i in range(3) if (guarded/f'official-{i}.json').exists()]
    for i in retry_draws:
        cert=load(guarded/f'verifier-run-{i}.json')
        assert cert['workers']==2 and cert['circuit_sha256']==h
        assert [a['salt'] for a in cert['draws']]==[salts[i]]
        assert [a['draw'] for a in cert['draws']]==[i]
        assert cert['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
        assert cert['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    if 0 in retry_draws:
        first=load(out/'official-0.json')
        repeated=load(guarded/'official-0.json')
        assert repeated==first,[(k,repeated.get(k),v)for k,v in first.items() if repeated.get(k)!=v]
    all_draws=[]
    def read(which):
        t=[]
        for i,salt in enumerate(salts[:3 if which=='official' else 5]):
            path=(guarded if which=='official' and i in retry_draws else out)/f'{which}-{i}.json'
            if which=='official' and not path.exists():continue
            r=load(path)
            assert r['circuit_sha256']==h and r['verified_shots']==102400 and r['num_qubits']==info['Q']
            assert r['max_toffoli_count']==info['static_T']==329995
            assert r['num_ops']==info['ops'] and r.get('salt',salt)==salt
            for k,v in dict(m=4095,n=70,degree=12,r=2016,log2_delta=-128.).items():assert r[k]==v
            assert math.isclose(r['num_qubits']**2*r['repetition_factor']*r['toffoli_count'],r['score'],rel_tol=1e-14)
            if which=='official':
                e=load(out/f'engine-{i}.json')
                for k in fields:assert r[k]==e[k],(i,k,r[k],e[k])
            t.append(dict(verifier=which,draw=i,salt=salt,**{k:r[k] for k in fields}))
        all_draws.extend(t)
        return dict(passes=sum(r['status']=='PASS' for r in t),draws=len(t),shots=sum(r['verified_shots']for r in t),
                    value_errors=sum(r['value_errors']for r in t),phase_errors=sum(r['phase_errors']for r in t),
                    mean_t=statistics.mean(r['toffoli_count']for r in t),mean_score=statistics.mean(r['score']for r in t))
    google=read('official');engine=read('engine')
    for r in (google,engine):
        r.update(speedup=sample/r['mean_score'],observed_error_rate=(r['phase_errors']+r['value_errors'])/r['shots'])
    bad=[]
    for i in range(5):
        e=load(out/f'engine-{i}.json')
        p=out/f'failures-{i}.json'
        hits=load(p) if p.is_file() else []
        for kind in ('value','phase'):
            assert sum(len(row[kind])for row in hits)==e[kind+'_errors']
            for row in hits:
                for lane in row[kind]:
                    assert 0<=lane<256 and 0<=row['batch']<400
                    bad.append(dict(salt=salts[i],kind=kind,batch=row['batch'],lane=lane,zero_based_shot=row['batch']*256+lane))
    with open(root/'draws.csv','w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=all_draws[0].keys());writer.writeheader();writer.writerows(all_draws)
    s0=load(out/'smoke.json')
    assert s0['verified_shots']==4096 and s0['circuit_sha256']==h
    assert not s0['sampler_check']['mismatches']
    stages=[]
    for r in info['stages']:
        s=r['stage'];base=next(t for t in oldr['stages']if t['stage']==s)
        alt=next(t for t in control['stages']if t['stage']==s)
        if not r['static_T']and not base['static_T']:continue
        row=dict(stage=s,reference_static=base['static_T'],control_static=alt['static_T'],release_static=r['static_T'],saved=base['static_T']-r['static_T'])
        if all((build/f'receipts/counts/charged-{i}.json').is_file()for i in range(3)):
            counts=[load(build/f'receipts/counts/charged-{i}.json') for i in range(3)]
            for i,c in enumerate(counts):assert c['digest']==h and c['salt']==salts[i]and c['total']==all_draws[-5+i]['toffoli_count']
            row['first_three_salts_mean']=statistics.mean(next(t['charged']for t in c['table']if t['stage']==s)for c in counts)
        stages.append(row)
    assert sum(r['saved']for r in stages)==941
    if 'first_three_salts_mean' in stages[0]:assert abs(sum(r['first_three_salts_mean']for r in stages)-statistics.mean(q['toffoli_count']for q in all_draws[-5:-2]))<1e-7
    with open(root/'stages.csv','w',encoding='utf-8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=stages[0].keys());writer.writeheader();writer.writerows(stages)
    mem={}
    for act in ('compiler','smoke','engine','official',*[f'guarded-{i}'for i in retry_draws]):
        if act!='official':assert (build/f'receipts/{act}.rc').read_text().strip()=='0'
        lines=(build/f'receipts/{act}.memory').read_text().splitlines()
        attrs={k:int(lines[lines.index(k)+1])for k in ('memory.max','memory.peak','memory.swap.peak')}
        assert attrs['memory.max']<=3584*1024**2
        attrs['peak_above_3584MiB_bytes']=max(0,attrs['memory.peak']-3584*1024**2)
        if act=='official':
            initial=(build/'receipts/official-headroom.txt').read_text().splitlines()
            attrs['initial_limit']=int(initial[2])
            attrs['peak_before_reduction']=int(initial[4])
            attrs['oom_kill']=int(next(z.split()[1] for z in lines if z.startswith('oom_kill ')))
            attrs['interrupted_after_draws']=1
            assert attrs['initial_limit']==3584*1024**2
            pack(build/'receipts/official-headroom.txt','receipts/official-headroom.txt')
        else:
            assert attrs['peak_above_3584MiB_bytes']==0
        mem[act]=attrs
    results=dict(circuit_sha256=h,bytes=report['release']['bytes'],Q=info['Q'],static_T=info['static_T'],ops=info['ops'],
        baseline_sample_cost=sample,default_reference_score=old['score'],default_reference_static=oldr['static_T'],
        default_score_change=all_draws[0]['score']-old['score'],default_mean_t_change=all_draws[0]['toffoli_count']-old['toffoli_count'],
        official=google,engine=engine,smoke={k:s0[k]for k in fields},shared_salts=[v['salt'] for v in all_draws[:-5]],distinct_full_shots=engine['shots'],
        pending_official=[s for s in salts[:3] if s not in [v['salt']for v in all_draws[:-5]]],independent_process_retries=retry_draws,
        failures=bad,per_draw=all_draws,stage_summary=stages,memory=mem,
        best_case_target_t=290e9/(889**2*ref['repetition_k0_to_k6'][0]),
        mean_score_over_target=google['mean_score']-290e9,source_hash=report['source_archive'])
    save(root/'results.json',results)
    for p in out.glob('*.json'):pack(p,'receipts/'+p.name)
    for p in guarded.glob('*.json'):pack(p,'receipts/retries/'+p.name)
    for p in (build/'receipts').glob('guarded-*.log'):pack(p,'receipts/retries/'+p.name)
    for p in (build/'receipts').glob('anon-*.log'):pack(p,'receipts/retries/'+p.name)
    for p in (build/'receipts/counts').glob('*.json'):pack(p,'counts/'+p.name)
    pack(build/'receipts/cost_audit.py','counts/cost_audit.py')
    for tag,sub in [('build','release'),('rebuild','recheck')]:
        src=root/sub/D
        for p in ['stack/jet.json','stack/placement.json','stack/emission.log','stack/lower.log','stack/fusion_counts.json','stack/lowering.json','stack/local/first.resources.json','receipts/jet_tests.json','receipts/compiler.memory','receipts/compiler.rc']:
            pack(src/p,tag+'/'+Path(p).name)
    for p in list((build/'receipts').glob('*.rc'))+list((build/'receipts').glob('*.memory')):pack(p,'receipts/'+p.name)
    for p in ['results.json','rebuild.json','stages.csv','draws.csv','check-only.log','METHOD.md','REBUILD.md','RESULTS.md','NOTICE','LICENSE','summarize_result.py','audit_rebuild.py','package.py']:
        pack(root/p,p)
    with zipfile.ZipFile(root/'evidence.zip','w',compression=zipfile.ZIP_DEFLATED)as z:
        for p in sorted(ev.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(ev).as_posix())
    files=['dqi.kmb','source.zip','evidence.zip','results.json','rebuild.json','draws.csv','stages.csv','METHOD.md','REBUILD.md','RESULTS.md','NOTICE','LICENSE']
    (root/'SHA256SUMS.txt').write_text(''.join(f'{sha(root/f)}  {f}\n' for f in files))
    print(json.dumps({k:results[k]for k in ['official','engine','failures','default_mean_t_change','best_case_target_t','stage_summary','memory']},indent=2))
if __name__=='__main__':main()
