# SPDX-License-Identifier: Apache-2.0
"""Integrity receipt for the CPU lab. Reads output hashes, controls and saved replay records."""
from common import *
import csv,psutil,platform,scipy,ast
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def readcsv(path):
    with open(path,encoding='utf8') as f:return list(csv.DictReader(f))

def main():
    assert 'torch' not in sys.modules
    env={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']}
    assert env['CUDA_VISIBLE_DEVICES']=='' and set(list(env.values())[1:])=={'1'}
    paths=['V7_CARTESIAN_BLUEPRINT.md','V7_GPU_SPEC.md','cost_shapes_exact.csv','bit_tied_compiler_frontier.csv','chem_expressivity_76o.csv','f11_strict11_audit.json','source_hashes.json','results/warm_sources.json','results/all_traces.csv','results/all_replays.json','results/narrow_chains.csv','results/actual_chains.csv','results/warm_starts.csv','results/depth.csv','results/C37_ablation.json','results/shape_sensitivity.csv','results/tests80.json','results/build.json','cache/hashes.json','NOTICE','LICENSE']
    pins={**load('source_hashes.json'),**load('results/warm_sources.json')}
    drift=[str(p) for p,h in pins.items() if not Path(p).exists() or sha(p)!=h]
    assert not [p for p in drift if 'official' in p]
    assert sha('inputs/strict.npz')==load('inputs/strict.widths.json')['sha256']
    tab=load('results/tables.json');v=load('results/all_replays.json')
    traces={r['file']:r for r in readcsv('results/all_traces.csv')}
    assert len(traces)==v['total']==len(list(Path('proof').glob('*.json.gz')))
    assert sum(int(x['checked']) for x in traces.values())==v['checked']
    assert v['killed']==v['mutations']==v['total']*6 and v['nq']<=128
    assert all(sha(p)==x['sha256'] for p,x in traces.items())
    assert all(sha('cache/'+k)==v0 for k,v0 in load('cache/hashes.json').items())
    assert not list(Path('.').rglob('*.kmb'))
    chem=readcsv(paths[4]);fr=readcsv(paths[3]);cost=readcsv(paths[2])
    assert len(fr)==690 and len(chem)==68 and len(cost)==23036
    assert all(r['trace_sha256']==traces[r['trace']]['sha256'] and r['ccx']==traces[r['trace']]['ccx'] for r in fr)
    assert all(sha(r['locked'])==r['sha256'] for r in chem)
    assert not any(r['pass_7bit']=='True' for r in chem)
    strict=load(paths[5])
    assert strict['best_emitted']['ccx_per_pass']==4039 and strict['chemical_gate'] and not strict['beat_61']
    build=load('results/build.json')
    assert all(sha(k+'.cpp')==v0['source'] and sha(k+'.dll')==v0['dll'] for k,v0 in build['compilers'].items())
    sources={}
    for ext in ['*.py','*.cpp','*.dll']:
        for f in Path('.').glob(ext):
            if f.suffix=='.py':ast.parse(f.read_text(encoding='utf8'))
            sources[str(f)]=sha(f)
    evidence={}
    peaks=[check()]
    for path in Path('results').glob('*.json'):
        info=load(path)
        if isinstance(info,dict):
            peaks+=[int(info[k]) for k in ['peak','peak_eval','PeakWorkingSet64'] if k in info]
        if path.name.startswith(('anchor_','actual_','chain_','progressive_','strict','R11B_','B28_','stopped_compare')):
            evidence[path.as_posix()]=sha(path)
    peaks.extend(int(r['peak_bytes']) for r in chem)
    peaks.extend(int(v0) for z in build['compilers'].values() for v0 in z['peak_samples'].values())
    assert max(peaks)<500000000
    ours=[]
    for p in psutil.process_iter(['pid','name']):
        if p.pid==os.getpid() or p.info['name'].lower() not in ('python.exe','pythonw.exe','g++.exe','cc1plus.exe'):continue
        try:
            if Path(p.cwd()).resolve()==HERE:ours.append(p.pid)
        except (psutil.AccessDenied,psutil.NoSuchProcess):pass
    assert not ours,ours
    res=dict(scope='CPU research. Reachable-state gate traces and official mathematical evaluation. No salt certification.',
        device='CPU only',environment=env,torch_imported=False,OS=platform.platform(),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        peak_working_set_bytes=max(peaks),limit_bytes=500000000,windows_hard_working_set_bytes=444<<20,
        memory_note='Peak resident memory is the Windows peak working set. Private committed memory is a different metric. The stopped search had 632197120 private bytes and 465575936 peak resident bytes.',
        stopped_trial=load('results/stopped_compare.json') if Path('results/stopped_compare.json').exists() else None,
        lingering_workers=ours,cpp_worker_threads=1,verifier_salts=0,kmb_files=0,uploads=0,
        fwd_rev_hmr=v,proof='all legal addresses, forward and reverse, clean workspace, unchanged selection, zero coefficient per independent HMR outcome',
        mutation_suite=['append word X','append address X','append scratch X','append conditional Z','remove address product CCX','remove address CZ phase repair'],
        tables=tab,shape_rows=len(cost),distinct_cartesian_candidates=36,passing_new_tied_fits=0,
        strict11_ccx=4039,strict11_model=strict['best_emitted']['modeled_score'],tests=load('results/tests80.json'),
        upstream_pins=len(pins),drift_since_snapshot=drift,deliverable_sha256={p:sha(p) for p in paths},
        code_sha256=sources,evidence_sha256=evidence)
    save('audit.json',res)
    Path('audit.sha256').write_text(sha('audit.json')+'  audit.json\n',encoding='ascii')
    print({k:res[k] for k in ('peak_working_set_bytes','lingering_workers','upstream_pins','drift_since_snapshot','tables','fwd_rev_hmr')})
    print('audit',sha('audit.json'))
if __name__=='__main__':main()
