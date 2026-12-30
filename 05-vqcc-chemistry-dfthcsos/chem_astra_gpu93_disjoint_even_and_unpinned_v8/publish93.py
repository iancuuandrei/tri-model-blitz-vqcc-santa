# SPDX-License-Identifier: Apache-2.0
"""Derive the ledger and research decisions from audited receipts and archived traces."""
from audit93 import read,rel
from receipt92 import *
from controls93 import NAMES
import csv,math,shutil
A=read(HERE/'audit.json')
C=read(HERE/'raw_controls.json')
R=read(HERE/'raw_replays.json')
cert=C['certified']
refscore=cert['score']
def numbers(rec):
    v=rec['official']
    return dict(e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],lambda_eff=v['lambda_eff'],
      Lambda=v['Lambda'],gap_Ha=v['E_gap'],gap_in_domain=v['gap_in_domain'],passes=rec['passes'])
def score(r,k):return r['lambda_eff']*r['Q']*(r['T_nl']+2*k)
def cap(q,t,l):return math.ceil((refscore/(q*l)-t)/2)-1
def cite(v):return f"{v['e1_mHa']:.6f} / {v['e2_mHa']:.6f} / {v['lambda_eff']:.9f}"
def get(path):return index[path+'/table.cpu.json']
def pick(c,kind,n):
    choices=[v for v in ledger if v['receipt'].startswith(f'runs/A_{kind}_{c}_{n}_')]
    if not choices:return None
    return min(choices,key=lambda v:(not v['passes'],v['lambda_eff']>46.935,max(v['e1_mHa'],v['e2_mHa'])))
def stat(root):
    if not root.is_file():return []
    z=read(root)
    return [v['solver'] if 'solver' in v else v for v in z.get('trace',[]) if 'solver' in v or 'iterations' in v]
def verify_records():
    records=[]
    assert set(A['documents'])==set(R['records'])
    for key,proof in A['documents'].items():
        rec=R['records'][key]
        assert rec['sha256']==proof['sha256'] and rec['reference_reparsed'] and rec['metrics_equal_exactly']
        path=HERE/key
        allgreen=rec['passes']
        c=rec['shape'][-1]
        branch='hybrid' if key.startswith('hybrids/') else 'disjoint' if key.startswith('runs/A_') else 'adjacent'
        history=stat(path.parent/('hybrid.json' if branch=='hybrid' else 'recovery.json'))
        labels=read(path.parent/'hybrid.json')['labels'] if branch=='hybrid' else []
        r=dict(receipt=key,archive=rec['path'],sha256=rec['sha256'],track=branch,evidence='VERIFIED',shape=f'11/127/{c}',
            locks=','.join(str(k) for k in proof['locked']),odd_m=','.join(str(v['m']) for v in labels),**numbers(rec),
            Q=rec['resources']['Q'],T_nl=rec['resources']['T_nl'],cpu_pid=read(path)['process']['pid'],peak_cpu_bytes=proof['cpu_peak'],
            raw_replay='raw_replays.json#'+key,code_ccx=None,full_ccx=None,proof=None,score_status=None,projected_score=None,
            line_search_stops=sum('ABNORMAL' in v.get('stop','') for v in history))
        if 'partial' in proof:r['code_ccx']=','.join(str(x['ccx']) for x in proof['partial']['loaders'])
        if allgreen:
            p=proof['full']
            r.update(full_ccx=p['CCX'],proof=rel(path.parent/'full/proof.json'),score_status='PROJECTED',
                projected_score=score(r,p['CCX']),raw_replay=proof['raw'])
        else:assert 'full' not in proof
        records.append(r)
    return records
ledger=verify_records()
index={v['receipt']:v for v in ledger}
winners=sorted([v for v in ledger if v['passes']],key=lambda v:v['projected_score'])
champ=winners[0];bestccx=min(winners,key=lambda v:v['full_ccx'])
beaten=champ['projected_score']<refscore
if beaten:shutil.copyfile(HERE/champ['archive'],HERE/'best_table.npz')
shutil.copyfile(HERE/champ['raw_replay'],HERE/'independent_best.json')
with (HERE/'trials.csv').open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=ledger[0]);writer.writeheader();writer.writerows(ledger)
ladder=[]
for label,c,code in [('A1a',37,'omega'),('A1b',37,'local'),('A2a',42,'local'),('A2b',42,'omega')]:
    last=True
    for n in (2,4,7):
        sample=pick(c,code,n)
        assert bool(sample)==last
        last=bool(sample and sample['passes'])
        ladder.append(dict(track=label,C=c,kind=code,lock_count=n,locks=list(range(14,14-2*n,-2)),unit_ccx=183 if code=='omega' else 132,
            outcome=('PASS' if last else 'FAIL') if sample else 'NOT RUN',sample=sample))
adj={}
for i,c in enumerate([37,42]):
    name=NAMES[i];stage='reopen3' if c==37 else 'primary'
    base=C['records'][name+'/'+stage]
    row=dict(seed_sha256=read(HERE/'prep'/name/'meta.json')['seed_sha256'],reference_stage=stage,
        pinned=dict(**numbers(base),archive=base['path'],sha256=base['sha256'],raw='raw_controls.json#'+name+'/'+stage))
    for label,suffix,phase in [('equal65','_equal65',stage),('long65','_all65','reset'),('equal60','_equal',stage),
                               ('long60','',stage),('fresh_offsets60','','reset')]:
        v=get('runs/'+name+suffix+'/'+phase);d=row['pinned']
        row[label]=dict(**v,delta_vs_pinned={k:v[k]-d[k] for k in ('e1_mHa','e2_mHa','lambda_eff')})
    adj[str(c)]=row
hyp=[]
for c,q,t in [(37,405,6439),(42,407,6935)]:
    for charge in (132,183):
        k=2188+7*charge
        hyp.append(dict(C=c,locks=7,charge=charge,assumed_unlocked_ccx=2188,pass_ccx=k,lambda_eff=46.935,
            score=46.935*q*(t+2*k),status='PROJECTED',measured=False))
budget=cap(champ['Q'],champ['T_nl'],champ['lambda_eff'])
chproof=A['documents'][champ['receipt']]['full']
info=dict(discovery_id='D-CHEM-0029',status='VERIFIED',chemistry='FeMoCo76o113e',license='Apache-2.0',
    certified_reference=cert,certifications_here=0,thresholds=dict(e1_mHa=20,e2_mHa=20,lambda_eff=46.935,
        Lambda_strict_lower=49,gap_strict_lower_Ha=3.914898,gap_upper='2 * Lambda',max_local_Q=128),
    trials=len(ledger),passes=len(winners),all_raw_matches=R['exact_matches'],raw_controls=C['exact_matches'],
    raw_input_hashes=C['input_hashes'],line_search_stop_trials=sum(v['line_search_stops']>0 for v in ledger),
    mixed_bank_patch_ccx=0,resources=A['resources'],disjoint_ladder=ladder,adjacent=adj,passing_tables=winners,
    hybrid_audit=[v for v in ledger if v['track']=='hybrid'],best=champ,best_15_loader_proof=chproof,
    lowest_ccx=bestccx,beats_89=beaten,score_improvement_required=champ['projected_score']-refscore,
    at_best_lambda_strict_pass_cap=budget,additional_ccx_reduction_required=champ['full_ccx']-budget,
    hypothetical_schedules=hyp,decision=dict(adjacent_full_chain='NO-GO',seven_disjoint='NO-GO',two_even_plus_hybrid='GO for research only',
        release='retain #89',new_certification=False,cloud_launched=False),
    limitations=['A finite set of optimizer runs does not exclude other basins or codes.',
      'The 65-column variant changes root closure as well as pinning. Matched step counts do not equate gradient evaluations.',
      'Peak device occupancy is sampled at stage boundaries. Allocator peak is separate.',
      'Seven-lock entries assume leader prices and a feasible table. No such table passed the preceding gate.'])
savejson(HERE/'RESULTS.json',info)
lines=[];add=lines.append
add('# FeMoCo76o113e · Disjoint locks and full prefix training')
add(f"""**Keep #89.** The lowest modeled score here is **{champ['projected_score']/1.e6:.6f}M** at **{champ['full_ccx']:,} CCX/pass**. That is {(champ['projected_score']-refscore)/1.e6:.6f}M above the incumbent. The [37-copy table]({champ['archive']}) passed at {cite(champ)}. Its two-body margin is {20-champ['e2_mHa']:.6f} mHa.

**CERTIFIED** applies only to the inherited #89 result of {refscore:,.8f}. The inherited summary records 282,816 shots. Each of its three score receipts matched the stored hash. No new certification or submission took place.

**VERIFIED** covers {len(ledger)} table evaluations in separate CPU interpreters, {R['exact_matches']} exact raw-FCIDUMP reproductions and all 15 symbolic loaders on each of {len(winners)} passing tables. **PROJECTED** covers all new scores. The strict limit at the best table's normalization is {budget:,} CCX/pass. It still needs {champ['full_ccx']-budget} fewer CCX. The record-only export was omitted because the score exceeds #89.

[Comparison](comparison.html) · [Trials](trials.csv) · [Results data](RESULTS.json) · [Independent best replay](independent_best.json) · [All raw replays](raw_replays.json) · [Controls](raw_controls.json) · [Audit](audit.json) · [Reproduction](REPRODUCE.md) · [Discovery](discovery.json)

## VERIFIED · Disjoint ladder

The table shows the lowest maximum error among eligible runs at each rung, with passes preferred. Errors are in mHa. All gates apply jointly to the unrounded numbers. A dash means the previous rung failed.

|Track|Copies|CCX per lock|Even locks|e₁|e₂|λ_eff|Gate|
|---|---:|---:|---:|---:|---:|---:|---|""")
for v in ladder:
    r=v['sample']
    data=f"{r['e1_mHa']:.6f}|{r['e2_mHa']:.6f}|{r['lambda_eff']:.9f}|[{v['outcome']}]({r['receipt']})" if r else '—|—|—|NOT RUN'
    add(f"|{v['track']}|{v['C']}|{v['unit_ccx']}|{v['lock_count']}|{data}|")
add("""
The first two locks are Δ14 and Δ12. Four add Δ10 and Δ8. Seven would add Δ6, Δ4 and Δ2. Each pair can choose a separate common XOR per address and lane. All pairs still share the row order within each ρ, the 76 one-body addresses, the tensor fit, W and the offset constraints. All one-body addresses use the same code, including rows 64–75 in the mixed bank. Patch cost is zero.

Each disjoint trial starts from the #78 cold factors and matching grid. The order solver uses reverse topological elimination, pairing splits by low simultaneous curvature. The softer split in each terminal pair goes to the even word. This is a local scheduling heuristic. It does not imply a globally optimal order. Before projection the reordered grid exactly reproduced the original evaluator output on both shapes. For later hybrid reorders the sign gauge was also restored, preserving projectors to floating-point tolerance.

For m16 L12, the improved initializer prices the common bank syndrome by a min-plus trellis, searches the candidate syndromes and solves each four-address parity check with bounded lists. The fourth row follows from the other three. All changes are decoded back to exact legal words. For local L8 d80, one joint order prices all disjoint components before alternating legal bit-mask sweeps and within-group assignments. The two d80 trials failed at two locks. Four-lock trials were independent joint refits from #78 launched after a raw two-lock pass. The two-lock solution was not frozen.

## VERIFIED · Adjacent experiment

Each cell gives e₁ / e₂ / λ_eff. The 37-copy pair uses 183 + 183 CCX. The 42-copy pair uses 132 + 132 CCX. Both include the shared B12 endpoint.

|Protocol|37 copies|42 copies|
|---|---:|---:|""")
for name,label in [('pinned','#92 pinned 91%'),('equal65','0% pinned, B0–B12, 746 steps'),('long65','0% pinned, B0–B12, 2,902 steps with fresh offsets'),
                   ('equal60','0% pinned, B0–B11, 746 steps'),('long60','0% pinned, B0–B11, 2,902 steps'),
                   ('fresh_offsets60','0% pinned, B0–B11, 2,902 steps with fresh offsets')]:
    cells=[]
    for c in ('37','42'):
        v=adj[c][name];p=v.get('receipt','raw_controls.json')
        cells.append(f'[{cite(v)}]({p})')
    add('|'+label+'|'+'|'.join(cells)+'|')
add('')
for c in ('37','42'):
    v=adj[c]['equal65']['delta_vs_pinned']
    add(f"At {c} copies, the 746-step full-prefix change versus #92 was {v['e1_mHa']:+.6f} mHa in e₁, {v['e2_mHa']:+.6f} mHa in e₂ and {v['lambda_eff']:+.9f} in λ_eff.\n")
add("""The original zero-prior path releases B0–B11 but keeps B12 as the root of a fixed three-word component, allowing common-XOR proposals. The full-prefix experiment instead releases all 90,805 two-body angles in B0–B12. B13 and B14 start at their projected words. During progressive hardening, each of the 6,985 B12 coordinates chooses a common XOR across the three words by weighted angular distance. Both deltas are exact at closure. Intermediate continuous states have no circuit or chemistry claim. One-body words are recovered on CPU. All 17 GPU fits were run serially.

The matched runs use byte-identical #92 seeds, 746 accepted GPU steps and the same CPU schedules as the stated controls. The 37-copy control ends at reopen3, the 42-copy control at primary. A separate 110-wave arm uses 2,902 steps. Rebuilding the offsets in the new weight frame is an additional intervention. Pinning, damping, root closure and the location of discrete proposals are not separately identified. No unpinned endpoint passed. This is evidence against allocating a full-chain job under these schedules. Other seeds and objectives remain open.

## VERIFIED · Hybrid and full passes

All passing tables are listed in projected-score order. The selected odd probes tested m20 and m22 with B7, B9 or B11 following the joint price screen. The 42-copy two-odd result preserves the B12 and B14 locks, and reaches B7 at 238 CCX and B9 at 239 CCX. It is separate from the failed four-even rung.

|Copies|Locks and measured CCX|e₁|e₂|λ_eff|CCX/pass|Projected M|
|---:|---|---:|---:|---:|---:|---:|""")
for r in winners:
    loader=A['documents'][r['receipt']]['partial']['loaders']
    cells=', '.join(f"B{x['k']} {x['ccx']}" for x in sorted(loader,key=lambda v:v['k']))
    add(f"|{r['shape'].split('/')[-1]}|[{cells}]({r['raw_replay']})|{r['e1_mHa']:.6f}|{r['e2_mHa']:.6f}|{r['lambda_eff']:.9f}|[{r['full_ccx']}]({r['proof']})|{r['projected_score']/1.e6:.6f}|")
add(f"""
The [lowest-score pass]({champ['proof']}) uses B9 at 238 and B12 and B14 at 183. The smallest total count was {bestccx['full_ccx']:,} at 42 copies, where larger state-preparation costs increase the score. Loaded table SHA-256 for the best projected score is `{champ['sha256']}`.

|Loader|CCX|Local Q|HMR|Directed checks|Mutations rejected|
|---:|---:|---:|---:|---:|---:|""")
for v in chproof['loaders']:
    k=v['k'];f=Path(champ['proof']).parent/f'B{k}.json.gz'
    add(f"|[B{k}]({f.as_posix()})|{v['ccx']}|{v['qubits']}|{v['hmr']}|{v['checked']}|{v['rejected_mutations']}|")
add(f"""
All 1,473 addresses were replayed forward and backward for every loader. The independent simulator checked the selection, word, scratch and every HMR phase coefficient. Each pass has 44,190 directed checks and rejects 90 mutations. There are zero residual phases and zero Z_POW operations. The active domain is the legal address set and the two reachable endpoint words. Gate counts come from serialized operation lists.

## PROJECTED · Score arithmetic and Colab decision

The model is λ_eff × Q × (T_nl + 2 × CCX/pass). The official preparation model gives Q 405 and T_nl 6,439 at 37 copies, and Q 407 and T_nl 6,935 at 42 copies. The following scenarios assume exactly 2,188 CCX across eight leaders and λ_eff 46.935. No seven-lock table qualified.

|Copies|Seven followers at|Assumed CCX/pass|Projected M|
|---:|---:|---:|---:|""")
for v in hyp:add(f"|{v['C']}|{v['charge']}|{v['pass_ccx']}|{v['score']/1e6:.6f}|")
add(f"""
**NO-GO for a 12–14 adjacent-follower build on A100/H100.** Releasing the entire prefix did not pass the two-lock test. The four-even fits also failed, so a seven-even campaign is premature. More GPU throughput alone has no demonstrated route across these gates.

**GO for a bounded hybrid experiment.** Start from the 37-copy two-even pass, retain both legal XORs and optimize the three soft odd components jointly with the prefix and offsets. Keep the 42-copy two-odd result as a regression fixture. Only advance a schedule after all three chemistry gates, the gap and a raw replay pass, then price the actual 15 traces. A 37-copy refit at the present best normalization must fit within {budget:,} CCX/pass. The best existing hybrid is still short by {champ['full_ccx']-budget} CCX. No cloud job was started.

## Provenance and limits

The #78 source tables and converged factors, #92 licensed code, seeded controls, #89 compiler excerpts, official inputs and the council cache remained read-only. This is a continuation of cold-FCIDUMP factors. All published chemistry numbers come from the original evaluator in CPU-only processes without Torch. The gates are e₁ and e₂ ≤20 mHa, λ_eff ≤46.935, Λ >49 and a valid gap in (3.914898, 2Λ]. All assignments and comparisons use unrounded values.

{info['line_search_stop_trials']} trial records include at least one abnormal optimizer line-search stop. They remain measured endpoints, with no claim of convergence or global optimality. The trials include continuations of the same seed. The ledger contains no projected full score for a failing or partially compiled table.

[GPU log](gpu_jobs.csv) records 17 serial jobs, a peak allocator reservation of {A['resources']['max_allocator_MiB']:.0f} MiB and a maximum boundary reading of {A['resources']['max_sample_MiB']} MiB. Device sampling is discontinuous. The working-set maximum was capped at 1,040 MiB per Python worker. [Final reading](gpu_final.csv) was 0 MiB. No binary circuit, WSL invocation, certification or upload was used. [SHA-256 inventory](SHA256SUMS.txt) and [license](LICENSE) accompany the evidence.
""")
(HERE/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
discovery=dict(discovery_id='D-CHEM-0029',title='Two disjoint 183-CCX transitions on both FeMoCo shapes and a passing 37-copy odd hybrid',
 source_run='sota_strike/'+HERE.name+'/RESULTS.json',status_tag='VERIFIED',parent_experiment_passed=beaten,
 hypothesis='Separating endpoint words permits low-cost even transitions to scale. Releasing B0 through B12 may remove the adjacent bottleneck.',
 mechanism='Pair commuting Givens splits by simultaneous stiffness, jointly permute addresses, price affine bank syndromes, close four-row parity checks, refit W and offsets and verify all gates. Test free B12 closure separately.',
 component='unified_solver',requires=['cold #78 grids and continuous states','fixed official shifts','joint within-rho order','seven-bit words'],
 provides=['verified disjoint pair at 37 and 42 copies','37-copy m22 odd hybrid','42-copy two-odd hybrid','full B12-root release diagnostic'],
 incompatible_with=['claiming single-lock prices for every follower','claiming official certification from modeled scores'],
 relaxes_assumptions=['independent common XOR for each disjoint pair','no fixed prefix entries in the adjacent diagnostic'],
 resource_delta=dict(best_ccx=champ['full_ccx'],best_modeled_score=champ['projected_score'],incumbent_ccx=3817,delta_ccx=champ['full_ccx']-3817,
 delta_modeled_vs_certified=champ['projected_score']-refscore,patch_ccx=0,min_ccx=bestccx['full_ccx'],max_local_qubits=128),
 assumptions=['same cold factors, shape and fixed-shift evaluator','only legal addresses and reachable endpoints','finite local search'],
 evidence=['RESULTS.json','audit.json','trials.csv','independent_best.json','raw_replays.json',champ['proof'],bestccx['proof']],
 counterexamples=['Both d80 disjoint pairs missed the error gates.','Both four-even m16 arms failed.','No zero-pinning adjacent arm passed.'],
 implementation_patch='prep93.py, quad93.cpp, coset93.cpp, train93.py, all65.py, recover93.py, hybrid93.py, triple93.py and audit93.py',
 reproduction_command='In a fresh source-only sibling copy, run . .\\env93.ps1 followed by & $py -u -B replay93.py',
 unresolved_questions=['Can three odd transitions coexist with the two passing 37-copy even locks?', 'Can a different four-pair ordering clear the chemistry gate?'])
savejson(HERE/'discovery.json',discovery)
print('published',len(ledger),len(winners),champ['archive'],champ['projected_score'],budget)

