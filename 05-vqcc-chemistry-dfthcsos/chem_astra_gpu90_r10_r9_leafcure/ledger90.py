# SPDX-License-Identifier: Apache-2.0
"""Compile a ledger from independent CPU receipts. Internal optimizer logs never supply a gate."""
from pathlib import Path
import math,json,csv,hashlib,sys,os
from datetime import datetime
root=Path(__file__).resolve().parent
os.chdir(root)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,z):Path(p).write_text(json.dumps(z,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fmt(shape):return '/'.join(map(str,shape))
def adjudicate(v):
    return bool(v['gap_in_domain'] and 3.914898<v['E_gap']<2*v['Lambda'] and v['Lambda']>49 and v['lambda_eff']<=46.935 and max(v['error_1'],v['error_2'])<=.020)
def table(rec,receipt,file,arm,phase,kind):
    a=rec['official']
    passed=adjudicate(a) and adjudicate(rec['post_sign'])
    assert rec['gate']==passed and rec['mixed_at_M16']==[0]*5
    assert rec['archive_sha256']==sha(file)
    return dict(shape=fmt(rec['shape']),arm=arm,phase=phase,kind=kind,e1_mHa=1000*a['error_1'],e2_mHa=1000*a['error_2'],
          Lambda=a['Lambda'],E_gap=a['E_gap'],lambda_eff=a['lambda_eff'],gate=passed,mixed_at_M16='0/0/0/0/0',
          sha256=rec['archive_sha256'],source=str(file).replace('\\','/'),receipt=str(receipt).replace('\\','/'),pid=rec['process']['pid'],brot=7)
def compile_data():
    rows=[];receipts=[];seeds={};align={};waves={};outcomes=[];arms={}
    def add(rec,row):
        proc=rec['process']
        assert proc['torch_imported']==False and proc['CUDA_VISIBLE_DEVICES']=='-1'
        assert rec['checker']=='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words'
        assert rec['input_sha256']==pins
        rows.append(row)
        receipts.append(proc)
    pins=read('control83.json')['input_sha256']
    for f,phase in [('control83','null2'),('control83_probe','probe_protected')]:
        rec=read(f+'.json')
        row=table(rec,f+'.json',f+'.npz','protected83',phase,'imported finished control' if phase=='null2' else 'imported provisional control')
        add(rec,row)
        if phase=='null2':outcomes.append(row)
    for p in sorted(Path('runs').glob('*/*/candidates/*/dfthc_math.json')):
        name,arm,phase=p.parts[1],p.parts[2],p.parts[4]
        rec=read(p)
        kind='endgame' if arm.startswith('endgame') else 'provisional'
        if arm=='protected83':kind='imported provisional control'
        row=table(rec,p,p.with_name('candidate.npz'),arm,phase,kind)
        add(rec,row)
        if kind=='endgame' and (p.parents[2]/'report.json').exists():
            best=read(p.parents[2]/'report.json')['best']
            if best['stage']==phase:
                assert best['archive_sha256']==row['sha256']
                outcomes.append(row)
    for p in sorted(Path('results').glob('diag_*.json'))+sorted(Path('results').glob('nearest_*.json')):
        rec=read(p)
        source=Path(rec['source'])
        assert rec['sha256']==sha(source/'state.json')
        for k,h in read(source/'state.json').items():assert sha(source/(k+'.npy'))==h
        name,arm,phase=source.parts[1:]
        if 'label' in rec: arm,phase=rec['label'],'nearest'
        if phase=='gap_corrected':seeds[fmt(rec['shape'])]=rec['e2_mHa']
        if phase.startswith('turn1_'):
            waves.setdefault(name+'/'+arm,{})[phase[6:]]=rec['e2_mHa']
        add(rec,dict(shape=fmt(rec['shape']),arm=arm,phase=phase,kind=rec['kind'],e2_mHa=rec['e2_mHa'],source=source.as_posix(),
                pid=rec['process']['pid'],brot=rec.get('brot',rec.get('broT')),sha256=rec['sha256'],receipt=p.as_posix()))
    for p in sorted(Path('runs').glob('*/align*/report.json')):
        v=read(p)
        assert len(v['history'])==20 and all(e['candidates']==600 for e in v['history'])
        assert all(e['validation_delta']<=0 and e['train_delta']<0 and e['mixed_at_M16']==[0]*5 for e in v['history'] if e['accepted'])
        align['/'.join(p.parts[1:3])]={k:v[k] for k in ['method','initial_cost','final_cost','accepted','seed','tests','parent_sha256','sha256','mixed_at_M16']}
    for p in sorted(Path('runs').glob('*/*/report.json')):
        v=read(p)
        if v.get('status')=='locked':
            arms['/'.join(p.parts[1:3])]={k:v[k] for k in ['tree','best','accepted','evals','wall_s','allocator_peak_MiB','candidate_sha256','passes']}
    for w in waves.values():
        if '320' in w and '240' in w:
            w['rise_mHa2']=w['320']**2-w['240']**2
            w['remaining_mHa2_at_240']=400-w['240']**2
    for row in rows:
        if row['shape'] in seeds and row['brot']==7:
            row['quadrature_excess_mHa']=math.sqrt(max(0,row['e2_mHa']**2-seeds[row['shape']]**2))
    dev=list(csv.DictReader(Path('devices.csv').open()))
    reports=[]
    for p in sorted(Path('runs').glob('*/*/events.jsonl')):
        if p.parent.name=='protected83' or p.as_posix()=='runs/B/continuous/events.jsonl': continue
        events=[json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        reports.extend(events)
    helpers=[json.loads(line) for line in Path('helpers.jsonl').read_text().splitlines()]
    stats=dict(peak_gpu_sample_MiB=max([int(d['used_MiB']) for d in dev]+[e.get('smi_MiB',0) for e in reports]),
        peak_gpu_reserved_MiB=max(e.get('reserved_peak_MiB',0) for e in reports),
        largest_worker_rss_bytes=max(e.get('peak_host_bytes',0) for e in reports),
        largest_CPU_helper_rss_bytes=max(e['peak_rss'] for e in helpers if not e['torch']),
        first_start=next(d['date'] for d in dev if d['event']=='before' and d['used_MiB']=='0'),
        last_stage=dev[-1],receipt_count=len(receipts),unique_verifier_pids=len(set(d['pid'] for d in receipts)),
        all_verifiers_CPU_only=True,final=Path('gpu_final.csv').read_text().strip() if Path('gpu_final.csv').exists() else None)
    if stats['final']:
        assert int(stats['final'].splitlines()[-1].split(',')[-1].strip().split()[0])==0
    assert stats['largest_worker_rss_bytes']<=1800000000 and stats['peak_gpu_sample_MiB']<=3584
    with open('trials.csv','w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames='shape arm phase kind brot e1_mHa e2_mHa Lambda E_gap lambda_eff gate mixed_at_M16 quadrature_excess_mHa sha256 pid source receipt'.split())
        writer.writeheader()
        writer.writerows(rows)
    return dict(pilot=90,official_input_sha256=pins,continuous_gap_corrected_mHa=seeds,alignment=align,raw_waves=waves,arm_summary=arms,finished_tables=outcomes,
        passes=[x for x in rows if x.get('gate') and x['kind']=='endgame'],trials=rows,resource_model=read('results/costs.json'),monitor=stats)
if __name__=='__main__':
    data=compile_data()
    save('ledger90.json',data)
    print(json.dumps(data['monitor'],indent=2))

