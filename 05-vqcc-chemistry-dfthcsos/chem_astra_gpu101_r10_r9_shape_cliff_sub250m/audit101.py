# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Check evidence integrity, CPU admission, memory receipts and actual shape costs."""
from receipt92 import *
from import101 import A,B,index,X
from start101 import SEEDS,TREE,SCHEMA
from orientation import pure
import csv,hashlib
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def audit():
    checkenv()
    assert X==HERE
    header=read('preflight.json')
    assert header['pins']==PINS and header['tree_file']==TREE and header['schema']==SCHEMA
    assert digest('runs/archived10.npy')==header['tree_edges']==index(A)['runs/B/alignrefined/output/edges.npy']
    assert digest(HERE.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json')==SCHEMA
    assert digest('LICENSE')=='cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'
    assert not list(HERE.rglob('*.kmb'))
    assert digest('fci_cache/receipt.json')==header['cache']
    load()
    for r,h in SEEDS.items():
        p=HERE/'runs'/f'start{r}'
        assert digest(p/'state.json')==h==header['states'][str(r)]
        z=read(p/'cpu.json')
        assert abs(z['expected_mHa']-z['e_c_mHa'])<1e-7
        src=HERE.parent/z['source']
        assert digest(src/'state.json')==h and all(np.array_equal(a,states.read(src)[k]) for k,a in states.read(p).items())
    sources={}
    for doc in ('import101.json','derivations.json'):
        for name,src in read(doc).items():
            folder=HERE.parent/src['source']
            assert folder in (A,B)
            assert src['sha256']==digest(folder/name)==index(folder)[name],name
            sources[name]=src['sha256']
    hosts=[];tables=[];sealed=[];grids=[];gpu=[];proofs=[]
    def cpu(m):
        assert m['CUDA_VISIBLE_DEVICES']=='-1' and m['torch_imported']==False
        hosts.append(m['peak_host_bytes'])
    cpu(header['process'])
    for p in sorted(HERE.rglob('*.cpu.json')):
        v=read(p)
        if 'official' not in v:continue
        f=p.with_name(p.name[:-9]+'.npz')
        assert f.is_file() and digest(f)==v['sha256'],p
        assert exact_pass(v['official'])==v['passes']
        assert v['resources']==resource(*v['shape'])
        cpu(v['process']);tables.append(str(f.relative_to(HERE)))
    for p in (HERE/'runs').rglob('state.json'):states.read(p.parent)
    for p in sorted((HERE/'runs').rglob('cpu.json')):
        v=read(p)
        assert v['inputs']==PINS
        if v.get('kind')=='continuous':
            assert digest(p.parent/'state.json')==v['state_sha256']
            assert digest(p.parent/'corrected.npz')==v['corrected_sha256']
            assert abs(v['e_c_mHa']-1000*v['official']['error_2'])<1e-7 and v['resources']==resource(*v['shape'])
            cpu(v['process']);sealed.append(p.parent.relative_to(HERE).as_posix())
        else:
            assert digest(p.parent/'report.json')==v['report']
            assert digest(p.parent/'grid.npz')==v['rows'][-1]['grid_sha256']
            report=read(p.parent/'report.json')
            assert report['source_state']==digest(HERE/'runs'/v['source']/'state.json')
            assert [r['wave'] for r in v['rows']]==([64] if report['mode']=='probe' else [240,488,736,984,1044,1144])
            rewrite=v['rows'][-1]['rewrite']
            assert rewrite['transitions']==14 and rewrite['rewrite_passes']==rewrite['rewrite_tests']==64
            assert rewrite['rows']==76+np.prod(report['shape'][:2]) and rewrite['max_error']<1e-13
            prev=None
            for z in v['rows']:
                cpu(z['process'])
                state=p.parent/z['state']
                assert digest(state/'state.json')==z['sha256']==report['hashes'][z['state']]
                arr=states.read(state)
                assert abs(z['e2_mHa']-z['vectors']['error_2']*1000)<1.e-9
                assert z['locked']==arr['locked'].sum()
                if prev is not None:
                    assert arr['locked'][prev['locked']].all()
                    assert np.array_equal(prev['theta'][prev['locked']],arr['theta'][prev['locked']])
                prev=arr
                mid=HERE/('intervals_'+p.parent.name)/(z['state']+'.json')
                if mid.exists():
                    d=read(mid)
                    assert d['row']['sha256']==z['sha256'] and d['official']==z['vectors']
                    cpu(d['process'])
            assert prev['locked'].all()
            grids.append(p.parent.name)
    if Path('raw_vectors101.json').exists():
        independent=read('raw_vectors101.json')
        assert len(independent['endpoints'])==len(sealed)+sum(len(read(HERE/'runs'/d/'cpu.json')['rows']) for d in grids)
        cpu(independent['process'])
    for p in sorted((HERE/'runs').glob('*/events.jsonl')):
        ev=[json.loads(s) for s in p.read_text().splitlines()]
        rep=read(p.parent/'report.json')
        assert ev[0]['tag']=='start' and ev[-1]['tag']=='clear'
        assert ev[0]['cache']==header['cache'] and not ev[0]['tf32'] and '5050' in ev[0]['gpu']
        for name,h in ev[0]['sources'].items():assert digest(name)==h,name
        host=max(v['peak_host_bytes'] for v in ev)
        alloc=max(v['reserved_peak_MiB'] for v in ev)
        mem=max(v.get('smi_MiB',0) for v in ev)
        assert host<=rep['peak_host_bytes'] and mem==rep['sampled_peak_MiB'] and alloc==rep['allocator_peak_MiB']
        hosts.append(rep['peak_host_bytes'])
        if 'records' in rep:
            steps=rep['records'][-1]['delta']
            assert steps=={'depth10':75000,'depth9':75000,'plus10':30000,'prune41':20000,'prune45':20000}[p.parent.name]
            for z in rep['records']:
                assert z['beta']==1.e-5 and z['gamma']==0 and not z['cone']
                assert read(p.parent/z['folder']/'cpu.json')['state_sha256']==z['state_sha256']
        else:
            assert len(rep['ledger'])==rep['waves']
            assert sum(r['it'] for r in rep['ledger'])==rep['accepted']
            if rep['mode']=='early':assert rep['waves']==1144 and sum(r['budget'] for r in rep['ledger'])==127178
        gpu.append(dict(stage=p.parent.name,peak_sample_MiB=mem,allocator_MiB=alloc,peak_host_bytes=rep['peak_host_bytes'],seconds=rep['wall_s'],pid=ev[0]['pid'],samples=sum('smi_MiB' in e for e in ev)))
    for p in sorted((HERE/'arms').glob('*/result.cpu.json')):
        d=read(p)
        if not d['passes']:continue
        f=p.parent/'proof.json';proof=read(f);rec=read(p.parent/'raw.json')
        assert rec['status_tag']=='VERIFIED' and rec['score_status']=='PROJECTED' and rec['passes'] and rec['reference_reparsed']
        assert rec['sha256']==digest(HERE/rec['path']) and rec['proof_sha256']==digest((HERE/rec['path']).parent/'proof.json')
        assert len(proof['rows'])==15 and proof['ccx']==rec['symbolic']['ccx']==sum(z['ccx'] for z in proof['rows'])
        assert proof['checked']==30*proof['A'] and proof['killed']==proof['mutations']==90
        assert proof['max_nq']<=128 and proof['hmr_residual']==proof['z_pow']==0
        assert proof['source_sha256']==d['sha256']
        assert rec['projected_score']==(proof['T_nl']+2*proof['ccx'])*proof['Q']*rec['official']['lambda_eff']
        for row in proof['rows']:
            assert digest(HERE/row['trace'])==row['sha256'] and not any(row['secondary']['errors'].values())
            cpu(row['process'])
        cpu(proof['process']);cpu(rec['process'])
        proofs.append(dict(name=p.parent.name,sha256=rec['sha256'],trace=rec['proof_sha256'],checked_per_decoder=proof['checked'],rejected=proof['killed'],ccx=proof['ccx'],projected=rec['projected_score']))
    if proofs:
        winner=read('independent_best.json')
        assert winner['sha256']==digest('best_submission.npz') and winner['proof_sha256']==digest('proof_best.json')
        assert winner['projected_score']==min(k['projected'] for k in proofs)
        cpu(winner['process'])
    regression=read(HERE/'regression9/regression.json')
    assert regression['A']==76+9*127 and regression['H16']==77
    assert regression['checked_per_decoder']==30*regression['A'] and regression['mutations_rejected']==90
    assert regression['max_width']<=128 and not regression['chemistry_claim'] and regression['score'] is None
    cpu(regression['process'])
    rawfits=read(HERE/'raw_endpoints101.json')
    cpu(rawfits['process'])
    assert rawfits['inputs']==PINS
    for v in rawfits['endpoints']:
        assert digest(HERE/v['path'])==v['sha256'] and v['passes']==exact_pass(v['official'])
    assert all(v['exit_code']==0 for v in [read(p) for p in HERE.glob('*.job.json')])
    for p in HERE.glob('*'):
        if p.suffix in ('.py','.cpp','.ps1'):
            assert 'SPDX-License-Identifier: Apache-2.0' in p.read_text(encoding='utf-8-sig'),p.name
    for p in ('gpu_start.csv','gpu_final.csv'):
        lines=list(csv.reader(Path(p).read_text().splitlines()))
        assert len(lines)==2 and lines[1][2].strip()=='0 MiB' and '5050' in lines[1][1]
    hosts.append(peak_rss())
    peak=max(hosts)/1024**2
    maxcache=max(v['allocator_MiB'] for v in gpu)
    maxmem=max(v['peak_sample_MiB'] for v in gpu)
    assert peak<=1038 and maxcache<=1190 and maxmem<=1500
    out=dict(verified_inputs=header,official_preparation_sha256=digest(cp.__file__),official_verify_sha256=digest(HERE.parents[1]/'data/official/verifiers/dfthcsos/verify.py'),
         upstream_files_checked=len(sources),continuous=sealed,locked_grids=grids,gpu_stages=gpu,all_integrity_checks_passed=True,target_met=any(v['projected']<260380000 for v in proofs),selected_fits_reparsed=len(rawfits['endpoints']),r9_compiler_regression={k:v for k,v in regression.items() if k not in ('rows','process')},chemistry_receipts=len(tables),symbolic=proofs,allocator_MiB=maxcache,
         sampled_device_MiB=maxmem,peak_windows_MiB=peak,device_start_MiB=0,device_final_MiB=0,working_set_limit_MiB=1034,cpu_worker_limit=2,thread_env={k:os.environ[k] for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']},
         binary_circuits=0,certified=False,score_status='PROJECTED',raw_vector_count=len(independent['endpoints']) if Path('raw_vectors101.json').exists() else 0)
    if '--verify' in sys.argv:
        historical=read('audit101.json')
        assert all(historical[k]==v for k,v in out.items() if k!='peak_windows_MiB')
    else:savejson(HERE/'audit101.json',out)
    print('validated',len(gpu),len(tables),len(proofs),peak,maxcache,maxmem,flush=True)
if __name__=='__main__':audit()
