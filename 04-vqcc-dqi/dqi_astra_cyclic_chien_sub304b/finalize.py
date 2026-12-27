# SPDX-License-Identifier: Apache-2.0
"""Join only fully completed receipts and recheck all source and circuit hashes."""
from pathlib import Path
import hashlib,json,csv,math,statistics,shutil,re,sys,zipfile,io
here=Path(__file__).resolve().parent
r=here/'src/receipts'
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare():
    m=load(here/'dqi.resources.json')
    k=m['sha256']
    assert k==sha(here/'dqi.kmb')==sha(here/'src/dqi.kmb')
    with (here/'dqi.kmb').open('rb') as f, (here/'rebuild/dqi.kmb').open('rb') as g:
        size=0
        while True:
            x=f.read(4<<20);y=g.read(4<<20)
            assert x==y
            if not x:break
            size+=len(x)
    assert size==591065167 and sha(here/'rebuild/dqi.kmb')==k
    stages=load(here/'rebuild/dqi.resources.json')
    assert stages==m
    checkpoints=[]
    for path in ('stack/full.kmb','stack/local/jet.kmb','stack/local/retained.kmb','stack/local/merged.kmb','dqi.kmb'):
        a,b=[load((here/d/path).with_suffix('.resources.json')) for d in ('src','rebuild')]
        assert a==b
        checkpoints.append(dict(stage=path,sha256=a['sha256'],Q=a['Q'],static_T=a['static_T'],ops=a['ops']))
    with zipfile.ZipFile(here/'source.zip') as z:
        assert z.testzip() is None
        members=z.namelist()
        assert len(set(members))==len(members)
        for key in members:
            assert z.read(key)==(here/'rebuild'/key).read_bytes(),key
        assert all(not x.endswith(('.kmb','.kmx','.dll','.pyd','.exe','.so')) for x in members)
    check=dict(byte_identical=True,bytes_compared=size,sha256=k,structural_metadata_identical=True,source_archive_sha256=sha(here/'source.zip'),
               source_members_unchanged=len(members),emitter='Windows CPython 3.13, Kickmix native extension',builder_sha256=sha(here/'tmp/runtime/kickmix.cp313-win_amd64.pyd'),checkpoints=checkpoints)
    save(here/'rebuild.json',check)
    print(check,flush=True)
def join():
    m=load(here/'dqi.resources.json')
    k=m['sha256'];d=r/k[:16]
    assert load(here/'rebuild.json')['sha256']==k
    totals=load(d/'results.json')
    assert totals['sha256']==k and totals['num_ops']==m['ops'] and totals['qubits']==889
    assert totals['unique_shots']==512000 and totals['matched_salts']==3
    for name in ('draws.csv','official_stages.csv','engine_stages.csv'):
        shutil.copyfile(d/name,here/name)
    comparison=list(csv.DictReader((here/'receipts/reference/draws.csv').open()))
    ref=[v for v in comparison if v['implementation']=='official']
    parent_T=statistics.mean(float(v['toffoli_count']) for v in ref)
    parent_cost=statistics.mean(float(v['score']) for v in ref)
    comp=[];peak={}
    for kind,n in [('engine',5),('official',3)]:
        reports=[load(d/f'{kind}-{j}.json') for j in range(n)]
        data=totals[kind]
        hrows=[load(r/f'dynamic/scan-{j}.json') for j in range(n)]
        assert all(a['salt']==b['salt'] and a['circuit_sha256']==b['sha256']==k and a['workers']==2 for a,b in zip(reports,hrows))
        assert all(a['reaction_depth']==22862 and a['status']=='PASS' for a in reports)
        assert len(set(a['salt'] for a in reports))==n
        denom=n*102400
        def sumcol(s):return sum(x[s] for x in hrows)
        a=sumcol('active_checks');z=sumcol('zero_masks');holes=sumcol('admitted')
        st=sumcol('scan_total')
        assert abs(st/denom-data['stage_means']['chien'])<1e-8
        assert st==44045*denom-6*z-4*holes-5*sumcol('untouched_zeros')
        assert a+holes==241*denom
        base=44286*denom-11*z
        data['same_mask_chien']=dict(check_slots=241,active_total=a,admitted_zero_masks=holes,zero_masks=z,
             untreated_zeros=sumcol('untouched_zeros'),mean_active=a/denom,mean_original=base/denom,mean_new=st/denom,
             gate_shots_saved=base-st,mean_saved=(base-st)/denom)
        for i,(p,c) in enumerate(zip(reports,hrows)):
            if kind=='official':
                e=load(d/f'engine-{i}.json')
                for t in ('CCX','CCZ','CSWAP','HMR'):assert e['shot_operation_counts'][t]==p['shot_operation_counts'][t]
                for t in ('score','num_qubits','value_errors','phase_errors','verified_shots','reaction_depth','toffoli_count','salt'):assert e[t]==p[t]
            comp.append(dict(provider=kind,salt=p['salt'],shots=p['verified_shots'],value_errors=p['value_errors'],phase_errors=p['phase_errors'],
                T=p['toffoli_count'],score=p['score'],scan=c['mean_scan'],prior_scan_same_masks=c['same_mask_parent'],saved=c['mean_saved'],
                checks=c['active_checks'],admitted=c['admitted'],seconds=p['seconds']))
        logfiles=list(r.glob(kind+'-*.log'))
        assert len(logfiles)==1,logfiles
        txt=logfiles[0].read_text(errors='replace')
        found=re.findall(r'Memory peak bytes (\d+)',txt)
        assert found,txt[-500:]
        peak[kind]=int(found[-1]);assert peak[kind]<3.5*(1<<30)
        assert 'oom_kill 0' in txt,txt[-600:]
    smoke=load(r/'native.json')
    assert smoke['sha256']==k and smoke['result']['shots']==4096 and smoke['result']['value_errors']==smoke['result']['phase_errors']==0
    peak['native']=smoke['peak_working_set_bytes']
    assert peak['native']<2.5*(1<<30)
    totals['peak_bytes']=peak
    totals['reaction_depth']=22862
    totals['source_zip_sha256']=sha(here/'source.zip')
    totals['source_bytes']=(here/'source.zip').stat().st_size
    totals['circuit_bytes']=(here/'dqi.kmb').stat().st_size
    totals['baseline']=dict(parent_mean_T=parent_T,parent_mean_cost=parent_cost,change_T=totals['official']['mean_T']-parent_T,
        change_cost=totals['official']['mean_cost']-parent_cost,supplied_reference=304332000000,cost_above_reference=totals['official']['mean_cost']-304332000000)
    totals['planning']=dict(checks=[241,331,406],widths=[14,20,25],optimal_fixed_order=True,optimal_order_proven=False,
                fixed_norm_upper_all_orders=[325,439,534],nonzero_field_points=4095,gauge_omissions=69,
                scanned=4026,fixed_trace_rank=631,full_dimension=3464,scan_dimension=3395,spectral_norm_rank=12416,unrestricted_AND=32891)
    totals['draws']=comp
    save(here/'results.json',totals)
    with (here/'charges.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=comp[0]);out.writeheader();out.writerows(comp)
    print(json.dumps({a:totals[a] for a in ['engine','official','baseline','peak_bytes']},indent=2))
def package():
    key=load(here/'dqi.resources.json')['sha256']
    entries={}
    def add(path,member=None):
        p=here/path
        assert p.is_file(),path
        entries[member or str(path).replace('\\','/')]=p.read_bytes()
    for a in ('RESULTS.md','METHOD.md','LIMITS.md','README.md','NOTICE','LICENSE','rebuild.json','dqi.resources.json','results.json','draws.csv','charges.csv','official_stages.csv','engine_stages.csv','dynamic.py','finalize.py','report.py','orders.html'):
        add(a)
    for a in ('official-memory.csv','rebuild.log','release.log','lower.log','compact.log','certify.log','initial-smoke.log','dynamic5.log'):
        add('receipts/'+a)
    for p in (here/'receipts/reference').glob('*'):add(p.relative_to(here))
    for p in r.rglob('*'):
        if not p.is_file():continue
        name=p.relative_to(r)
        if p.suffix.lower() not in ('.csv','.log','.txt','.json'):continue
        if name.parts[0] in ('counts','dynamic') and not p.name.startswith('scan-'):continue
        if 'xor_circuit' in p.name:continue
        add(p.relative_to(here),'verification/'+name.as_posix())
    for name in ('trace_scan.json','fusion_counts.json','placement.json','lowering.json','jet.json','stages.json','full.resources.json'):
        add('src/stack/'+name,'intermediate/'+name)
    entries['EVIDENCE.sha256']=''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name,data in sorted(entries.items())).encode('utf-8')
    dest=here/'evidence.zip'
    with zipfile.ZipFile(dest,'w') as archive:
        for name,raw in sorted(entries.items()):
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            archive.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=8)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert all(z.read(n)==v for n,v in entries.items())
    sums={f:sha(here/f) for f in ('dqi.kmb','source.zip','evidence.zip','results.json','dqi.resources.json','draws.csv','charges.csv','METHOD.md','LIMITS.md','RESULTS.md','rebuild.json','orders.html')}
    assert sums['dqi.kmb']==key and sums['source.zip']==load(here/'rebuild.json')['source_archive_sha256']
    (here/'SHA256SUMS.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()),encoding='utf-8')
    print(sums)
if __name__=='__main__':
    for action in sys.argv[1:]:dict(compare=compare,join=join,package=package)[action]()

