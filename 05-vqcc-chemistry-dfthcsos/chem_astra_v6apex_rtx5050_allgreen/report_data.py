# SPDX-License-Identifier: Apache-2.0
"""Measured chemistry, legal-row mixed ranks and explicit loader sensitivities."""
from readback import np,HERE,digest,PINS
from physics import savejson
from resources import csv_file
import csv,json,math,sys
def read(p):return json.loads(p.read_text())
# Only per-batch CCX numbers transcribed from the published #61 RESULTS.md.
NEON=[284,270,271,272,273,267,271,274,273,270,272,271,271,273,274]
assert sum(NEON)==4086
def score(v,C):return v['Q']*v['lambda_eff']*(v['T_nonloader']+2*C)
def subset(path):
    v=read(path.with_suffix('.widths.json'));rec=read(path.with_suffix('.official.json'))
    assert v['sha256']==rec['archive_sha256']==digest(path)
    a=rec['official']
    active=v['followers'];nf=len(active)
    assert a['lambda_eff']==v['lambda_eff'] and a['gap_in_domain']
    out=dict(archive=path.relative_to(HERE).as_posix(),shape='/'.join(map(str,rec['shape'])),sha256=digest(path),
         strict=rec['gate'],e1_mHa=1000*a['error_1'],e2_mHa=1000*a['error_2'],lambda_eff=a['lambda_eff'],
         Lambda=a['Lambda'],E_gap=a['E_gap'],gap_in_domain=a['gap_in_domain'],Q=v['Q'],T_nl=v['T_nonloader'],
         followers=nf,indices=' '.join(map(str,active)),post_sign_M16=' '.join(map(str,v['post_sign_m16'])),
         input_M16=' '.join(map(str,v['input_m16'])),checks=v['checks_replayed'])
    for target in [250,243.73,238]:
        out[f'budget_{target}']=math.ceil((target*1e6/(v['Q']*v['lambda_eff'])-v['T_nonloader'])/2)-1
    assert out['budget_250']==v['ccx_max_sub_250']
    prices={'reference61':NEON,'bounded':None}
    fn=path.with_suffix('.schedule.json')
    if fn.exists():
        s=read(fn)
        assert s['complete'] and s['sha256']==v['sha256'] and s['gauge']==v['gauge']
        assert [x['k'] for x in s['batches']]==list(range(15))
        for x in s['batches']:
            assert x['peak_width']<=128 and x['truth_replayed'] and x['phase_witnesses_replayed']
            assert x['ccx']==x['W']+x['lo']+x['hi']
        prices['bounded']=[x['ccx'] for x in s['batches']]
        assert sum(prices['bounded'])==s['total']
    for label,by_batch in prices.items():
        total=sum(by_batch) if by_batch else None
        left=sum(c for i,c in enumerate(by_batch) if i not in active) if by_batch else None
        out[label+'_ordinary_ccx']=left
        out[label+'_38_ccx']=total
        out[label+'_38_projection']=score(v,total) if total else None
        for price in (175,180,185,195,205):
            out[label+f'_if_{price}']=score(v,left+nf*price) if left is not None else None
        for target in (250,243.73):
            out[label+f'_mean_ceiling_{target}']=(out[f'budget_{target}']-left)/nf if nf and by_batch else None
    profile=path.with_suffix('.ordinary.json')
    left=None;hybrid=None
    if profile.exists():
        r=read(profile)
        assert r['sha256']==v['sha256'] and r['gauge']==v['gauge']
        assert r['followers_not_counted']==active
        assert [x['k'] for x in r['batches']]==[i for i in range(15) if i not in active]
        assert all(x['peak_width']<=128 and x['truth_replayed'] and x['phase_witnesses_replayed'] and
                   x['ccx']==x['W']+x['lo']+x['hi'] for x in r['batches'])
        left=sum(x['ccx'] for x in r['batches'])
        assert left==r['total']
        if prices['bounded']:
            hybrid=left+sum(prices['bounded'][i] for i in active)
    out['replayed_ordinary_ccx']=left
    out['combined_38_ccx']=hybrid
    out['combined_38_projection']=score(v,hybrid) if hybrid else None
    for price in (172,175,180,185,195,205):
        out[f'ordinary_plus_{price}']=score(v,left+nf*price) if left is not None else None
    for target in (250,243.73):
        out[f'ordinary_mean_cap_{target}']=(out[f'budget_{target}']-left)/nf if nf and left is not None else None
    return out

def write():
    rows=sorted([subset(p) for p in HERE.glob('submission_*.npz')],key=lambda t:(t['shape'],t['followers'],t['e2_mHa']))
    csv_file(HERE/'releases.csv',rows)
    var=rows+[subset(p) for p in sorted((HERE/'variants').glob('submission_*.npz'))]
    csv_file(HERE/'all_releases.csv',var)
    cold=[];probes=[];gpu=[]
    for n in ('A','B','C','D'):
        root=HERE/'runs'/n
        z=read(root/'continuous'/'official_vectors.json')
        rec=read(root/'probe'/'report.json')
        s='/'.join(map(str,z['shape']))
        c=dict(name=n,shape=s,steps=z['steps'],e_c=z['stages'][0]['e_c_mHa'],
               corrected=z['stages'][1]['e_c_mHa'],lambda_corrected=z['stages'][1]['lambda_eff'],
               probe=min(x['e2_mHa'] for x in rec['trials']),tree=rec['best'],state=z['stages'][0]['sha256'])
        for t in rec['trials']:probes.append(dict(name=n,shape=s,**t))
        for d in ('lock','focus'):
            p=root/d/'report.json'
            c[d]=read(p)['e2_mHa'] if p.exists() else None
        cold.append(c)
    csv_file(HERE/'continuous.csv',cold);csv_file(HERE/'probes.csv',probes)
    projected=[];chem=[]
    for f in sorted((HERE/'runs').glob('*/*/events.jsonl')):
        ev=list(map(json.loads,f.read_text().splitlines()))
        if not ev:continue
        name,stage=f.parts[-3:-1]
        if 'smi_MiB' in ev[0]:
            gpu.append(dict(name=name,stage=stage,pid=ev[0]['pid'],status=ev[-1]['tag'],elapsed_s=ev[-1]['elapsed_s'],
                peak_RSS_bytes=max(x['peak_host_bytes'] for x in ev),peak_allocator_MiB=max(x.get('reserved_peak_MiB',0) for x in ev),
                peak_sampled_MiB=max(x.get('smi_MiB',0) for x in ev)))
        p=f.parent/'report.json'
        if not p.exists():continue
        z=read(p)
        if 'followers' in z and 'e2_mHa' in z:
            projected.append(dict(name=name,stage=stage,kind=z.get('status','grid'),followers=z['followers'],
                 initial_mHa=z.get('initial_mHa'),two_body_mHa=z['e2_mHa'],provisional_one_body=True,
                 source=z.get('source'),grid_sha=z.get('state')))
        for x in ev:
            if x['tag']=='cpu_checked':
                a=x['metrics']
                chem.append(dict(name=name,stage=stage,candidate=x['phase'],e1_mHa=a['error_1']*1000,
                                e2_mHa=a['error_2']*1000,lambda_eff=a['lambda_eff'],gap_in_domain=a['gap_in_domain'],
                                passes=x['passes'],strict=x['target'],sha256=x['sha256']))
    csv_file(HERE/'workers.csv',gpu);csv_file(HERE/'training.csv',projected);csv_file(HERE/'chemistry.csv',chem)
    devices=list(csv.DictReader((HERE/'devices.csv').open()))
    active=None
    for d in devices:
        key=d['name'],d['stage']
        if d['event']=='before':
            assert not active and not int(d['used_MiB'])
            active=key
        if d['event']=='run':assert key==active
        if d['event'].startswith('after') and int(d['used_MiB'])==0:
            assert active==key
            active=None
    jobs=list(map(json.loads,(HERE/'helpers.jsonl').read_text().splitlines()))
    resource=dict(device_peak_MiB=max(int(x['used_MiB']) for x in devices),device_last_MiB=int(devices[-1]['used_MiB']),
        gpu_workers=len(gpu),in_progress=active,device_samples=len(devices),allocator_peak_MiB=max(x['peak_allocator_MiB'] for x in gpu),
        cpu_peak_commit_bytes=max(j['peak_commit'] for j in jobs),cpu_peak_rss_bytes=max(j['peak_rss'] for j in jobs),
        chemistry_candidates=len(chem),named=len(rows),with_variants=len(var),n_strict=sum(z['strict'] for z in var))
    assert resource['cpu_peak_commit_bytes']<1500000000 and resource['cpu_peak_rss_bytes']<500000000 and resource['device_peak_MiB']<=4096
    savejson(HERE/'resources.json',resource)
    print(resource)
    for r in rows:print(r['archive'],r['e1_mHa'],r['e2_mHa'],r['lambda_eff'],r['reference61_if_185']/1e6)
if __name__=='__main__':write()
