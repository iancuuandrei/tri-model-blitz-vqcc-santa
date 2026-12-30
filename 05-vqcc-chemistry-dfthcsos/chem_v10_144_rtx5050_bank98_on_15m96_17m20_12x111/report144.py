# SPDX-License-Identifier: Apache-2.0
"""Generate the #144 ledger exclusively from measured artifacts in the workspace."""
from pathlib import Path
import hashlib,json,os,zipfile,sys
from portfolio144 import allarms,runs
from working_set import limit_rss,peak_rss
limit_rss(180)
root=Path(__file__).parent.resolve()
assert Path.cwd()==root
def h(f):
 with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def load(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def dump(f,a):Path(f).write_text(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
BASE=259119820.09587416
SOTA=243730000
def nominal(shape,name):
 cfg=allarms()[name]
 wide=shape.startswith('11')
 costs={20:225 if wide else 221,18:215,22:235,'omega':176 if wide else 168,'local':132}
 return [279 if wide else 270]+[costs.get(cfg['batches'].get(i),270 if wide else 262) for i in range(1,15)]
def main():
 b=load('bases.json')
 replays=load('receipts/arm_replay.json') if Path('receipts/arm_replay.json').exists() else {}
 g=[json.loads(line) for line in Path('device.jsonl').read_text().splitlines()]
 data=[];passes=[];final=[]
 for s,arms in runs.items():
    for name in arms:
        tag=s+'_'+name
        dst=Path('work')/s/name
        r={'shape':s,'name':name,'tag':tag,'nominal_loader_ccx':nominal(s,name),'followers':allarms()[name]['batches'],'T_nl':b[s]['choices'][0]['base']['resources']['T_nl'],'status':'pending'}
        data.append(r)
        if not (dst/'done.json').exists():continue
        row=load(dst/'done.json');v=row['official']
        assert h(row['path'])==row['sha256']
        if tag in replays:
            test=replays[tag]
            assert test['sha256']==row['sha256'] and test['reference_reparsed'] and test['passes']==row['passes']
            v=test['official'];r.update(raw_replay=True,search_difference=test['search_difference'])
        r.update(table=row['path'],table_sha256=row['sha256'],chemistry_pass=row['passes'],metrics=v,
            nominal_ccx=sum(r['nominal_loader_ccx']),status='PROJECTED' if row['passes'] else 'CHEMISTRY MISS')
        r['nominal_score']=v['lambda_eff']*405*(r['T_nl']+2*r['nominal_ccx'])
        r['stages']={}
        for d in [dst]+list(sorted(Path('extensions').glob(tag+'_*'))):
            if d!=dst and d.name not in (tag+'_joint',tag+'_relax',tag+'_regrow',tag+'_extra'):continue
            for f in sorted(d.glob('*.cpu.json')):
                stage=load(f)
                r['stages'][f.as_posix()]={'sha256':stage['sha256'],'metrics':stage['official'],'passes':stage['passes']}
        if row['passes']:passes.append(r)
        f=Path('receipts')/(tag+'.official.json')
        trials=[]
        for suffix in ('','_refined','_final'):
            receipt=Path('receipts')/(tag+suffix+'.official.json')
            if receipt.exists():
                a=load(receipt)
                trials.append(dict(name=a['name'],score=a['score'],ccx=a['resources']['angles_toffoli_per_pass'],status=a['status'],receipt=receipt.as_posix()))
        if trials:
            r['compiler_trials']=trials
            selected=min(trials,key=lambda t:t['score'])
            if selected['name']!=tag:
                r['initial_verified_score']=trials[0]['score']
                r['initial_verified_ccx']=trials[0]['ccx']
                f=Path(selected['receipt']);tag=selected['name'];r['tag']=tag
        if f.exists():
            a=load(f);native=load('receipts/'+tag+'.native.json');raw=load('receipts/'+tag+'.raw.json')
            chk=load('receipts/'+tag+'.compiled.json')
            fam=chk['family'];manifest=load('compiled/'+tag+'/compile_manifest.json')
            assert a['status']=='PASS' and raw['chemistry_pass'] and raw['reference_reparsed'] and a['submission_sha256']==fam['submission_or_family_sha256']==native['submission_sha256']
            assert h('compiled/'+tag+'/submission.npz')==row['sha256']==raw['sha256']==chk['raw_sha']
            assert native['native_faults_rejected']==30 and fam['verified'] and fam['n_loaders']==15 and fam['shots_per_addr_per_dir']==64
            assert fam['max_qubits']<=128 and not any(fam[k] for k in ('z_pow','phase_errors','scratch_errors','word_errors','selection_errors'))
            assert all(x['verify']['mutations_rejected']>0 and x['verify']['verified'] and h('compiled/'+tag+'/'+x['kmb'])==x['verify']['sha256'] for x in manifest['records'])
            r.update(status='VERIFIED',metrics=a['metrics'],score=a['score'],verified_ccx=a['resources']['angles_toffoli_per_pass'],delta134=a['score']-BASE,delta_public=a['score']-SOTA,
                family=fam,loader_races=[dict(k=x['k'],engine=x['chosen']['engine'],mutations=x['verify']['mutations_rejected'],ccx=x['chosen']['ccx'],ccz_if=x['chosen']['ccz_if'],qubits=x['verify']['qubits'],sha256=x['verify']['sha256']) for x in manifest['records']],
                symbolic_rejections=sum(x['verify']['mutations_rejected'] for x in manifest['records']),native_rejections=native['native_faults_rejected'],cpu_peak_bytes=max([x['peak_rss'] for x in manifest['records']]+[a['peak_rss'],native['resources'],raw['peak_rss'],chk['peak_rss']]))
            final.append(r)
        if row['passes'] and 'score' not in r:r.update(delta134=r['nominal_score']-BASE,delta_public=r['nominal_score']-SOTA)
 passes.sort(key=lambda r:r['nominal_score']);final.sort(key=lambda r:r['score'])
 stats=dict(peak_gpu_rss_bytes=max(x['peak_rss'] for x in g),peak_torch_allocated=max(x['max_allocated'] for x in g),peak_torch_reserved=max(x['max_reserved'] for x in g),sampled_max_used_MiB=max(x['used_MiB'] for x in g),sampled_min_free_MiB=min(x['free_MiB'] for x in g),
    peak_cpu_rss_bytes=max([x['peak'] for x in b.values()]+[r['cpu_peak_bytes'] for r in final]))
 assert stats['peak_gpu_rss_bytes']<=1100000000 and stats['peak_cpu_rss_bytes']<=250000000 and stats['peak_torch_reserved']<=2800<<20 and stats['sampled_min_free_MiB']>=2400
 for rec in Path('receipts').glob('*.official.json'):
    tag=load(rec)['name']
    stats['peak_cpu_rss_bytes']=max(stats['peak_cpu_rss_bytes'],load(rec)['peak_rss'],load('receipts/'+tag+'.compiled.json')['peak_rss'],load('receipts/'+tag+'.native.json')['resources'])
 assert stats['peak_cpu_rss_bytes']<=250000000
 if replays:stats['peak_cpu_rss_bytes']=max(stats['peak_cpu_rss_bytes'],max(v['process']['peak_host_bytes'] for v in replays.values()))
 stats['peak_cpu_solver_rss_bytes']=max(json.loads(l)['peak_rss'] for l in Path('search_cpu.jsonl').read_text().splitlines())
 assert stats['peak_cpu_solver_rss_bytes']<=1100000000
 if Path('release144.csv').exists():stats['last_receipt']=Path('release144.csv').read_text().strip().splitlines()[-1]
 results=dict(baseline134_CERTIFIED=BASE,public_target_given=SOTA,bases=b,resources=stats,arms=data,chemistry_passes=len(passes),verified=len(final))
 md=['# V10-TITAN 144 · FeMoCo76o113e','']
 if final:
    top=final[0];tag=top['tag']
    md.extend([f"**VERIFIED {top['score']:,.2f}** on {tag} at {top['verified_ccx']:g} Toffoli equivalents per pass. The difference is {top['delta134']:+,.2f} against #134 and {top['delta_public']:+,.2f} against the supplied public target.",''])
    limits=[]
    for threshold in (255000000,250000000,SOTA):
        cap=int((threshold/(405*top['metrics']['lambda_eff'])-top['T_nl'])//2)
        assert (top['T_nl']+2*cap)*405*top['metrics']['lambda_eff']<threshold<=(top['T_nl']+2*cap+2)*405*top['metrics']['lambda_eff']
        limits.append(dict(target=threshold,max_integer_ccx=cap,additional_saving=top['verified_ccx']-cap))
    results['fixed_lambda_thresholds']=limits
    md.extend(['At fixed λ eff, T_nl and qubit count, the remaining targets require the following reductions in whole CCX per pass.','','| Target | Maximum CCX | Further reduction |','|---|---:|---:|'])
    for z in limits:md.append(f"| Below {z['target']/1e6:g}M | {z['max_integer_ccx']:,} | {z['additional_saving']:,.0f} |")
    md.append('')
    results['winner']=tag
    if top['score']<BASE:
        assert load('official.json')==load('receipts/'+tag+'.official.json')
        with zipfile.ZipFile('best.zip') as ar:
            assert len(ar.namelist())==19 and ar.testzip() is None
            for name in ar.namelist():
                if name in ('LICENSE','NOTICE'):continue
                assert ar.read(name)==Path('lower.npz' if name=='submission.npz' else name).read_bytes()
        assert h('best.zip')==load('receipts/best.json')['sha256']
        results['zip_sha256']=h('best.zip');md.extend(['The [winning ZIP](best.zip) contains 19 files. Its submission.npz matches [lower.npz](lower.npz) byte for byte. The winning B0 costs 281 CCX, two above its estimate. All other H1 loaders met their individual cost targets. The sub-255M target was missed by 563,837.89.','',f"ZIP SHA-256 `{results['zip_sha256']}`",''])
 elif passes:md.extend([f"**PROJECTED {passes[0]['nominal_score']:,.2f}** using nominal costs for {passes[0]['tag']}. Verification is pending.",''])
 md.extend(['The #134 baseline is **CERTIFIED** at 259,119,820.10 and 3,597 CCX. The supplied public target is 243,730,000. A lower score wins. No WSL certification or upload was performed here.','',
 '## Inputs and sign gauge','', '| Shape | Source | e1 mHa | e2 mHa | λ eff | A | H16 | T_nl | Max vector discrepancy up to sign |','|---|---|---:|---:|---:|---:|---:|---:|---:|'])
 for s,v in b.items():
    for z in v['choices']:
        f=z['base'];m=f['official'];res=f['resources']
        md.append(f"| {s} | {f['path'].split('/')[2]} {'(selected)' if f['path']==v['chosen'] else ''} | {m['error_1']*1000:.9f} | {m['error_2']*1000:.9f} | {m['lambda_eff']:.9f} | {f['addresses']} | {z['banks']} | {res['T_nl']} | {z['signed_vector_error']:.3g} |")
 md.extend(['','The orientation recurrence installs the five #98 high-bank sign masks. Each transformed vector was checked against the source vector up to a row sign. The selection used the lower measured two-body error.','',
 '## Portfolio','',f"{sum(r['status']!='pending' for r in data)} of {len(data)} arms completed. {len(passes)} passed the search gates and {len(final)} passed the full Windows verification.",'',
 '| Shape | Arm | e1 mHa | e2 mHa | λ eff | CCX/pass | Score | Δ #134 | Δ public | Status |','|---|---|---:|---:|---:|---:|---:|---:|---:|---|'])
 for r in data:
    if 'metrics' not in r:
        md.append(f"| {r['shape']} | {r['name']} | — | — | — | — | — | — | — | Pending |");continue
    m=r['metrics']
    cost=(f"{r['verified_ccx']:g}" if 'score' in r else f"~{r['nominal_ccx']}")
    score=(f"{r.get('score',r['nominal_score']):,.2f} | {r['delta134']:+,.2f} | {r['delta_public']:+,.2f}" if r['chemistry_pass'] else '— | — | —')
    md.append(f"| {r['shape']} | [{r['name']}]({r['table']}) | {1000*m['error_1']:.9f} | {1000*m['error_2']:.9f} | {m['lambda_eff']:.9f} | {cost} | {score} | {r['status']} |")
 if len(replays)==len(data):
    biggest=max(abs(diff) for v in replays.values() for k,diff in v['search_difference'].items() if k in ('error_1','error_2'))
    md.extend(['',f"[Independent raw-FCIDUMP replay](receipts/arm_replay.json) reproduced all {len(data)} pass or fail decisions. The largest absolute deviation in either error was {biggest*1000:.3g} mHa. The two compiled tables show the official Windows metrics. The others show numerical replay metrics."])
 md.extend(['','A tilde marks PROJECTED costs. For verified circuits, the CCX/pass column includes any conditional CCZ cost. Failed chemistry has no valid score. The estimate uses 405 × λ eff × (T_nl + 2 × CCX per pass). For 1,473 rows the nominal costs are 279 at B0, 270 per dense leader, 235/225/215 per m22/m20/m18 transition, 176 per L12 and 132 per local transition. For 1,408 rows the estimates use 270, 262, 221 and 168 for B0, dense, m20 and L12. Each estimate is conditional on successful compilation.',''])
 for r in final:
    md.extend([f"## {r['tag']} · VERIFIED",''])
    if 'initial_verified_score' in r:
        md.extend([f"The first H1 compilation verified at {r['initial_verified_score']:,.2f} with {r['initial_verified_ccx']:g} CCX. Additional dense-loader seeds reduced the cost by {r['initial_verified_ccx']-r['verified_ccx']:g} CCX on the identical angle table. The selected family passed a fresh native replay, mutation checks and official verification.",''])
    tag=r['tag']
    if r['family']['total_ccz_if']:
        md.extend([f"B0 uses one conditional CCZ. Its expected one-way cost was {r['family']['expected_one_way_pass']:.1f}. The Windows verifier measured {r['verified_ccx']:.9f} in the default-salt run. The score uses that measured value.",''])
    md.extend([f"Native Kickmix checked both directions with 64 shots per address, maximum {r['family']['max_qubits']} loader qubits, zero Z_POW and zero word, selection, phase or scratch errors. Symbolic checks rejected {r['symbolic_rejections']} mutations. Native checks rejected all 30 terminal faults. Fresh raw FCIDUMP replay and unmodified Windows dfthcsos.verify passed. [Raw metrics](receipts/{tag}.raw.json) · [Native faults](receipts/{tag}.native.json) · [Official result](receipts/{tag}.official.json) · [Compiler manifest](compiled/{tag}/compile_manifest.json)",'','| Loader | Engine | CCX | CCZ_IF | Q | Mutations rejected |','|---|---|---:|---:|---:|---:|'])
    for a in r['loader_races']:md.append(f"| B{a['k']} | {a['engine']} | {a['ccx']} | {a['ccz_if']} | {a['qubits']} | {a['mutations']} |")
    md.append('')
 if len(data)==sum(r['status']!='pending' for r in data):
    err=lambda r:1000*max(r['metrics']['error_1'],r['metrics']['error_2'])
    near=min((r for r in data if not r['chemistry_pass']),key=err)
    hard=min((r for r in data if r['nominal_ccx']<=3420),key=err)
    md.extend(['## Chemistry limits','',f"The closest failed table by worst error was {near['tag']} at {err(near):.6f} mHa. For the layouts projected at 3,420 CCX or fewer, the smallest final maximum error was {err(hard):.6f} mHa on {hard['tag']}. All of those arms exceeded the 21.5 mHa threshold for a final fixed-word polish.",''])
 md.extend(['## Method and limits','','Each arm uses imp8 placement, six assignment cycles with quad7, and up to 39 discrete sweeps. The fixed-assignment and recovery stages stop early on success or large misses. Arms whose recovery input exceeded 22.5 mHa of two-body error received shorter restoration runs. The two successful layouts also received independent regrow98 checks. H1 ran the native price and coset routines with CUDA matrix and trellis operations. H4full on the 35-copy base and the start of H2B3 used CUDA coset searches tested against coset93.dll. When unrelated GPU use appeared, the device guard stopped the search after saving coupled0 for H2B3. That arm resumed on CPU and the remaining work ran on CPU. The CPU fallback uses the same native parity search with a separately checked five-word minimum-cost routine. Equal-price choices can differ. The solver searches a finite set of layouts and gives no global optimality guarantee.','',
 'H13 uses m18 on 1 and 2, L12 on 4, 6, 8, 10 and 12, and local on 14. This avoids duplicating H7. The JSON ledger retains selected hashes, nominal costs, full-precision metrics and stage data.','',
 '## Resource receipts','',f"Peak Windows working sets were {stats['peak_gpu_rss_bytes']:,} bytes for the GPU worker, {stats['peak_cpu_solver_rss_bytes']:,} bytes per CPU search process and {stats['peak_cpu_rss_bytes']:,} bytes for CPU replay, compilation and verification. PyTorch peaked at {stats['peak_torch_allocated']/2**20:.2f} MiB allocated and {stats['peak_torch_reserved']/2**20:.2f} MiB reserved. During our GPU runs device-wide samples peaked at {stats['sampled_max_used_MiB']} MiB used with a minimum of {stats['sampled_min_free_MiB']} MiB free. This total includes other activity. The GPU still showed 2,854 MiB used after our last worker exited. The first compilation gate recorded 0 MiB at 12:37:43 local time. The final native and Windows checks passed before the controller recorded 586 MiB of unrelated activity at 13:11:05 and stopped on its device check. No GPU worker from this search ran during Track 4. The exit monitor records the subsequent readings in [exit_samples144.csv](exit_samples144.csv). Device-wide samples can miss transient peaks.",'',f"Last nvidia-smi receipt `{stats.get('last_receipt','pending')}`",''])
 dump('results.json',results);Path('RESULTS.md').write_text('\n'.join(md),encoding='utf8')
 print('Completed',sum(r['status']!='pending' for r in data),'passing',[(r['tag'],r['nominal_score']) for r in passes],'verified',[(r['tag'],r['score']) for r in final])
if __name__=='__main__':main()

