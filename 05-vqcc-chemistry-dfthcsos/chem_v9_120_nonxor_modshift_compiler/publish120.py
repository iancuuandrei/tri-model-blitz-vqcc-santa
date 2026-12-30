# SPDX-License-Identifier: Apache-2.0
"""Collect receipts, materialize the hash-matched family, project conditional scores."""
from chain120 import *
import math,platform
from itertools import product
from pathlib import Path
from statistics import mean

D38=S/'chem_v4_council/council_04/c4_leader_breaker_astra'
P116=S/'chem_v9_116_neon_repair_114_zeroccx_affine_banks'
modes=('affine','perbank')
ranks=(16,20,24,30)
sizes=(1501,1588)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rel(p):return Path(p).relative_to(ROOT).as_posix()
from functools import lru_cache
@lru_cache(None)
def heur(A):return verify.heuristic_costs(76,*SHAPES[A],7)
def cost(A,P,Q):
    h=heur(A)
    tq=h['persistent_qubits']+35+max(h['temporary_qubits'],Q-46)
    walk=h['toffoli']+2*P
    score=verify.score_from_metrics(ANCHOR['metrics'],dict(angles_qubits=Q,toffoli=walk,qubits=tq))
    return dict(pass_ccx=P,loader_q=Q,total_q=tq,walk_toffoli=walk,heuristic=h['toffoli'],projected_score=score)
def ceilings(A,threshold):
    h=cost(A,0,128)
    P=math.ceil((threshold/(h['total_q']*ANCHOR['lambda_eff'])-h['heuristic'])/2)-1
    assert cost(A,P,128)['projected_score']<threshold<=cost(A,P+1,128)['projected_score']
    return P
def price(n16,n20,l,nd=0):
    assert n16+n20+l+nd==15 and l>=1
    return dict(F16_L12=n16,F20=n20,leaders_including_B0=l,F16_dense=nd,
                **cost(1473,280+270*(l-1)+176*n16+225*n20+205*nd,128))
def profile():
    options=[]
    for l in range(1,16):
        for nd in range(16-l):
            for m in range(16-l-nd):
                options.append(price(m,15-l-nd-m,l,nd))
    front={}
    for target in (244000000,235000000):
        limit=ceilings(1473,target)
        win=[o for o in options if o['pass_ccx']<=limit]
        front[target]=dict(maximum_pass=limit,passing_profiles=len(win),min_L12_per_leader=[
            min((o for o in win if o['leaders_including_B0']==l and not o['F16_dense']),key=lambda z:z['F16_L12'])
            for l in sorted(set(o['leaders_including_B0'] for o in win if not o['F16_dense']))])
    return dict(frontier=front,all_profiles=options,conservative=3195,baseline=price(3,4,8))
def bundle():
    # Keep one local contiguous directory. Verify the SHA before reusing a prior receipt.
    out=ROOT/'champion/upgrade'
    chain=read('champion/chain.json')
    for k in range(15):
        tr=read(f'champion/trace_{k}.json')
        r=tr['receipt']
        p=out/f'angle_k_{k}.kmb'
        source=ROOT/r['path']
        assert sha(source.read_bytes())==r['sha256']==chain['kmb_sha256'][k]
        if not p.exists():p.write_bytes(source.read_bytes())
        assert sha(p.read_bytes())==r['sha256']
        if not p.with_suffix('.json').exists():
            dump(p.with_suffix('.json'),r|dict(path=rel(p),identity_replay_of=str(source)))
    fam=c.load_circuits(out)
    src=P100/'release/submission.npz'
    edges=verify.load_tree_edges(src,None)
    assert c.submission_sha256(fam,src,edges)==chain['submission_sha256']
    assert c.circuit_costs(fam)==chain['static']
    assert resources(1473,fam,7196)[0]==chain['resources']
def src_provenance():
    files=[OFF/'dfthcsos'/p for p in ['verify.py','SCORING_README.md','scoreinfra/circuits.py',
        'scoreinfra/costs_prepare.py','scoreinfra/dfthc_math.py','scoreinfra/reference.py']]
    for src,names in [(P100,['release/submission.npz','release/tree_edges.npy','release/NOTICE','verify_logs/salt0.json']),
                      (P103,['dynamic38.cpp','dynamic38.dll','compile_table.py','kmb_codec.py']),
                      (P108,['native.py','window.py','banks.py','bench.py','codesign.py','dag82.py','mixed_cubic.py','driver.dll']),
                      (P112,['engines.py','planes112.dll','fold112.py','follow112.py']),
                      (P115,['emit115.py','mixed.py','core115.py','fast115.py','steer.cpp','steer.dll']),
                      (P116,['test2_compiler.py']),(D38,['check.py','trace_index.json','circuits.jsonl.gz','NOTICE'])]:
        files.extend(src/n for n in names)
    files.append(Path(km.__file__))
    return {str(p):sha(p.read_bytes()) for p in files}
def collect():
    bundle()
    fs=['shared64','tag5','tag8','tag15','champion']
    receipts={}
    for p in sorted(ROOT.rglob('*.kmb')):
        r=read(p.with_suffix('.json'))
        assert r['sha256']==sha(p.read_bytes())
        assert r['Q']<=128 and r['counts']['CCX']==r['ccx']
        assert r['shots_per_direction']==r['A']*64 and r['negative_tests_rejected']==len(r['mutations'])>=23
        assert not any(r[k] for k in ('selection_errors','phase_errors','scratch_errors','word_errors','Z_POW'))
        assert r.get('native_toffoli',r.get('toffoli_by_direction'))==[r['ccx']*r['A']*64]*2
        if 'native_toffoli' in r:r['count_mode']='simulated'
        receipts[rel(p)]=r
    # Each affine matrix sidecar originally priced the generic high table.
    # Price the verified cheaper entry mask separately, retaining the old estimate.
    for key,r in receipts.items():
        if not key.startswith('matrix/'):continue
        bd=receipts[f"boundaries/A{r['A']}_{r['alpha_mode']}_b{r['b']}.kmb"]
        if 'forecast_entry_extra' in r:
            r['generic_entry_extra']=r.pop('forecast_entry_extra')
            r['verified_entry_extra']=bd['ccx']
            dump(Path(key).with_suffix('.json'),r)
        assert r['verified_entry_extra']==bd['ccx']
    chains={s:read(f'{s}/chain.json') for s in fs}
    for s,ch in chains.items():
        assert sum(z['shots_per_address'] for z in ch['chunks'])==64
        assert len(set(z['seed'] for z in ch['chunks']))==6
        assert ch['projected_score']==cost(1473 if s=='champion' else 1501 if s=='shared64' else 1588,
                ch['resources']['angles_toffoli_per_pass'],ch['resources']['angles_qubits'])['projected_score']
    un=read('unequal.json')
    records=[]
    for A,K,r,b,mode in product(sizes,(32,48,64,74),ranks,(3,4,7),modes):
        key=f'matrix/A{A}_K{K}_r{r}/{mode}_b{b}.kmb'
        x=receipts[key]
        entry_key=f'boundaries/A{A}_{mode}_b{b}.kmb'
        entry=receipts[entry_key]
        assert x['r']==r==x['source']['mixed_rank'] and x['K']==K and x['random_z_word_bit_errors']>0
        assert x['ccx']==x['components']['core']+2*sum(x['components']['sub'].values())
        # Retain the old generic table estimate only as historical metadata.
        row=cost(A,x['ccx']*15+entry['ccx'],max(x['Q'],entry['Q']))
        records.append(dict(A=A,K=K,r=r,b=b,mode=mode,verified_transition=x['ccx'],base=x['components']['core'],
                       entry_extra=entry['ccx'],kmb=key,entry_kmb=entry_key,**row))
    assert len(records)==len(un['unequal_replay'])==192
    assert all(v['fail_rows']>0 for v in un['unequal_replay'])
    orig=[read(f'champion/original_{k}.json') for k in range(15)]
    tr=[read(f'champion/trace_{k}.json') for k in range(15)]
    assert sum(r['ccx'] for r in orig)==3603 and sum(t['receipt']['ccx'] for t in tr)==3598
    for rec in orig:assert sha(Path(rec['path']).read_bytes())==rec['sha256']
    competitors=[]
    import follow112 as f
    w=champion()
    for k in range(15):
        x,y=ends(w,k)
        X,fan,hi,lo,sp=f.model(x^y)
        assert not sp or (not np.any(X[:,[9,11,13]]) and not any(lo[i] for i in [9,11,13]))
        alt={n:receipts[f'champion/alternatives/{n}_{k}.kmb']['ccx'] for n in ('dynamic','steer')}
        if len(fan)<30:alt['steer_reduced']=receipts[f'champion/alternatives/reduced_{k}.kmb']['ccx']
        assert tr[k]['receipt']['ccx']<=min(alt.values())
        competitors.append(dict(k=k,m=len(fan),omitted=sp,original=orig[k]['ccx'],d38=tr[k]['receipt']['ccx'],**alt))
    proof=read('proof.json')
    phase=read('phase.json')
    rss=max([peak(),phase['peak_bytes'],proof['peak_bytes'],un['peak_bytes']]+[r['peak_bytes'] for r in
            [*receipts.values(),*orig,*chains.values()]])
    stat=dict(files=len(receipts),unique_sha256=len(set(v['sha256'] for v in receipts.values())),
        per_file_min_mutations=min(v['negative_tests_rejected'] for v in receipts.values()),
        max_loader_q=max(v['Q'] for v in receipts.values()),peak_working_set=rss,
        hard_working_set_max=281000000,process_commit_max=287000000,job_commit_max=290000000,
        shots_per_direction_per_address=64,chunks=[12,12,12,12,12,4],
        cpu='Windows x64, CUDA hidden, OMP/MKL/OpenBLAS/Numexpr each 1',
        python=platform.python_version(),numpy=np.__version__,kickmix=str(km.__file__))
    return dict(verdict=dict(non_xor_involution='VERIFIER_LEGAL on the tested trajectory',
          generic_unequal_shift='FORBIDDEN as a general compiler by same-file reverse replay',
          strict_arbitrary_z='Only strict circuits implement the literal XOR oracle',
          chemistry='No fresh chemistry run. All new scores projected at the archived Astra 100 metrics.'),
          runtime=stat,source_sha256=src_provenance(),archived_reference=ANCHOR,
          anchors={A:dict(shape=SHAPES[A],max_pass_under_200M=ceilings(A,200000000)) for A in SHAPES},
          matrix=records,chains=chains,proof=proof,phase_audit=phase,unequal_replay=un,
          baseline_receipts=orig,trace_identity=tr,compiler_comparison=competitors,profiles=profile(),
          kmb_receipts=receipts,table_sha256={rel(p):sha(p.read_bytes()) for p in ROOT.rglob('*.np[yz]')})

if __name__=='__main__':
    result=collect()
    dump('results.json',result)
    print(result['runtime'],result['anchors'],result['profiles']['frontier'])
    print('under 200M',[(z['A'],z['K'],z['r'],z['b'],z['mode'],z['pass_ccx'],z['projected_score']) for z in result['matrix'] if z['projected_score']<200e6])
    print('peak',peak(),peak_commit())
    from report120 import write
    write(result)
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix.lower() in ('.md','.py','.ps1','.kmb','.json','.npz','.npy') or p.name in ('NOTICE','LICENSE')]
    Path('SHA256SUMS.txt').write_text(''.join(f'{sha(p.read_bytes())}  {rel(p)}\n' for p in sorted(files)),encoding='utf-8')
