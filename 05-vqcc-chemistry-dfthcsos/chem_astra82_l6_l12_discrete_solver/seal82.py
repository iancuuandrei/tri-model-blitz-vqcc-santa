# SPDX-License-Identifier: Apache-2.0
"""Seal linked evidence after all scoring and compilation processes have exited."""
from score82 import *
import re, csv, platform
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def main():
    v=read('results/final_verified.json');prep=read('cache/prep.json')
    for p,d in {**prep['inputs'],**prep['cache']}.items():assert sha(p)==d,p
    lab=HERE.parent
    copies={BASE:'chem_astra_v6apex_rtx5050_allgreen',STRICT:'chem_astra_v6apex_rtx5050_allgreen','tree_max_followers.npy':'chem_astra79_sub170ccx_and_tree_lab','table_prep77.py':'chem_neon77_hybrid_38_47_allgreen'}
    for nm in ['trace80.py','chains80.py','v7_tools80.py','cost80.py','synth.py','fusion80.py','beam.py','leaders.py','gates77.py','frontier.py','one80.py','planes.dll','planes.cpp','hybrid77.dll']:
        copies[nm]='chem_astra80_cartesian_subtrees_and_compiler'
    for nm,d in copies.items():assert sha(nm)==sha(lab/d/nm),nm
    checks=v['traces']
    for p,a in checks.items():
        assert a['sha256']==sha(p) and a['mutations']==a['killed']==6 and a['checked']==2946 and a['nq']<=128
    for p,d in v['trace_receipts'].items():assert sha(p)==d
    for nm,z in v['archives'].items():
        assert sha(z['archive'])==z['sha256']
        assert sha('receipts/'+nm+'.json')==z['receipt_sha256']
    rss_samples=[rss(),prep['peak'],v['peak'],read('results/tests.json')['peak']]
    def peaks(z):
        if isinstance(z,dict):
            for k,x in z.items():
                if k.startswith('peak') and isinstance(x,int):rss_samples.append(x)
                elif isinstance(x,(dict,list)):peaks(x)
        elif isinstance(z,list):
            for x in z:
                if isinstance(x,dict):peaks(x)
    for folder in ['receipts','results','proof']:
        for p in Path(folder).glob('*.json'):peaks(read(p))
    for p in Path('.').glob('*.log'):
        rss_samples.extend(map(int,re.findall('peak RSS ([0-9]+)',p.read_text(encoding='utf8',errors='replace'))))
    rss_samples+=list(read('results/build.json')['sampled_peaks'].values())
    assert max(rss_samples)<450000000
    with open('multi_follower_scaling.csv',newline='') as f:rows=list(csv.DictReader(f))
    valid=[r for r in rows if r['chemistry_pass']=='True']
    best=min(valid,key=lambda r:float(r['eligible_projection_M']))
    assert best['pass_ccx']=='4106' and best['id']=='extra06' and not any(r['beats_276_91M']=='True' for r in valid)
    assert not Path('best_cpu_v7_table.npz').exists()
    inputs={str(lab/d/n):sha(n) for n,d in copies.items()}
    for name in ['physics.py','coupled.py','offset_fit.py','grouped.py']:inputs[str(lab/'chem_astra_v6apex_rtx5050_allgreen'/name)]=sha(lab/'chem_astra_v6apex_rtx5050_allgreen'/name)
    aux=lab/'chem_astra80_cartesian_subtrees_and_compiler'/'cartesian.py';inputs[str(aux)]=sha(aux)
    files=[p for p in Path('.').glob('*') if p.is_file() and p.suffix in ('.md','.csv','.py','.cpp','.dll','.html','.zip','.ps1')]
    files+=list(Path('results').glob('*.json'))+list(Path('receipts').glob('*.json'))+[Path('LICENSE'),Path('NOTICE'),Path('cache/prep.json')]
    m={str(p):sha(p) for p in sorted(files)}
    report=dict(workspace=str(HERE),platform=platform.platform(),python=sys.version,NumPy=np.__version__,
        source_sha256=inputs,official=prep['inputs'],cache=prep['cache'],
        calibration=read('results/symmetry.json'),tests=read('results/tests.json'),build=read('results/build.json'),
        best_passing_projection=best,lowest_passing_single=read('receipts/limit16.json'),
        chemistry_method='unmodified dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words',
        shape=[11,127,42],brot=7,post_sign=True,score_formula='407 * lambda_eff * (6935 + 2 * CCX_per_pass)',
        conditional_release=False,official_salts=0,certified=False,upload=False,WSL=False,
        resources=dict(CUDA_VISIBLE_DEVICES=os.getenv('CUDA_VISIBLE_DEVICES'),torch_imported='torch' in sys.modules,
           threads={x:os.environ[x] for x in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},
           enforced_working_set_cap=392<<20,peak_RSS_bytes=max(rss_samples),peak_bound=450000000,
           scope='Windows peak working set of recorded numerical and compiler workers. Build subprocess peaks sampled by psutil.',
           solver_native_threads=1,worker_processes_at_exit=read('results/workers_stopped.json')),
        proof=dict(unique_rechecked_traces=len(checks),reachable_addresses=1473,directions=2,
           address_checks=sum(t['checked'] for t in checks.values()),hmr=sum(t['hmr'] for t in checks.values()),
           mutation_kills=sum(t['killed'] for t in checks.values()),max_loader_width=max(t['nq'] for t in checks.values()),
           proof_index='results/final_verified.json',index_sha256=sha('results/final_verified.json')),
        artifacts_sha256=m,archive_sha256={k:z['sha256'] for k,z in v['archives'].items()})
    save('audit.json',report)
    Path('audit.sha256').write_text(sha('audit.json')+'  audit.json\n')
    print(report['proof'],report['resources']['peak_RSS_bytes'],len(m))
if __name__=='__main__':main()
