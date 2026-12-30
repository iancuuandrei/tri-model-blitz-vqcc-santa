# SPDX-License-Identifier: Apache-2.0
"""Aggregate independent chemistry, prefix diagnostics and resource receipts."""
from pathlib import Path
import math,hashlib,json
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def receipt(name):return read(ROOT/'receipts'/f'{name}.json')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(key):
    raw=receipt('raw_'+key)
    pre,post=raw['checks']
    assert pre['sha256']==sha(f'runs/{key}_pre.npz') and post['sha256']==sha(f'exports/{key}.npz')
    assert not pre['strict_pass'] and not post['strict_pass']
    floors=receipt(key+'_floors');bound=receipt(key+'_bound')
    assert floors['file_sha256']==bound['sha256']==post['sha256']
    hist=receipt(key+'_trajectory')
    assert len(hist)==180 and hist[-1]['locked']==64125
    assert [r['stage'] for r in hist if r['mode']=='fine4']==list(range(171,181))
    s=dict(elapsed=hist[-1]['elapsed'],max_sign_error=max(x['sign_error'] for x in hist),positive_endpoints=sum(x['endpoints'] for x in hist),accepted=sum(x['lm_accepted'] for x in hist),extra113=sum(x.get('stage113',{}).get('accepted',False) for x in hist),lbfgs=sum(x['lbfgs'] for x in hist),stages=len(hist),clip_count=0)
    return dict(raw=raw,statistics=s,snap=receipt(key+'_snap'),trajectory=hist,floors=floors,group_bound=bound)
def main():
    inv=receipt('invariants')
    raw=receipt('raw_waves')
    waves=raw['checks']
    assert set(waves)==set(p.stem for p in Path('waves').glob('*.npz'))
    for k,v in waves.items():assert v['sha256']==sha('waves/'+k+'.npz')
    curves={k:get(k) for k in ['J1_k3','B1_k3']}
    devices={p.stem:read(p) for p in Path('receipts').glob('device_*.json')}
    assert all(v['allocated']==v['reserved']==0 for k,v in devices.items() if k!='device_pilot')
    runs=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    maxrss=max([r['rss_peak'] for r in runs]+[raw['peak_rss']]+[r['raw']['peak_rss_bytes'] for r in curves.values()]+[receipt(k+'_block')['rss'] for k in curves])
    peak=dict(rss_bytes=maxrss,allocated_MiB=max(v['max_allocated'] for v in devices.values())/2**20,reserved_MiB=max(v['max_reserved'] for v in devices.values())/2**20,cap_MiB=2600,backoffs=sum(r['kind']=='pause' for r in runs))
    assert maxrss<280000000 and peak['reserved_MiB']<=2600
    base=waves['J1_k3']['official']['lambda_eff']
    scores={}
    for k,ccx in [(3,3984),(4,3852),(5,3771),(6,3690),(7,3609)]:
        scores[str(k)]=dict(ccx=ccx,hypothetical=base*405*(5751+2*ccx))
    thresholds={str(t):math.ceil((t/(base*405)-5751)/2)-1 for t in (259195847.33,250000000,244000000,243000000)}
    projected=dict(assumed_lambda_eff=base,dense=292,r12L12=160,r20L12=211,scenarios=scores,strict_max_ccx=thresholds)
    joint={name:receipt(name+'_joint') for name in ['P2_k4','J1_k4','P1_k3']}
    data=dict(experiment=132,scope='FeMoCo dfthcsos',shape=[15,95,29],certified=None,verified=dict(waves=raw,endgames=curves,invariants=inv),packed_auxiliary=joint,projected=projected,official_score=None,compiled_loaders=[],shot_count=0,best_zip=None,track2='Gate failed on Track 1',track3='No qualifying table',resources=peak,devices=devices,baseline=259195847.33)
    Path('results.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf8')
    md=[]
    put=md.append
    put('<!-- SPDX-License-Identifier: Apache-2.0 -->\n# FeMoCo #132 · Rephased reverse pairs')
    put('**No qualifying seven-bit table.** Two three-follower checkpoints passed the endgame entry gate. Neither four-follower projection qualified. Both completed tables missed the chemistry gate. The supplied #129 score of 259,195,847.33 stands.')
    put('**CERTIFIED** · None. **VERIFIED** · Native Windows raw FCIDUMP chemistry, locked entries, ranks and masks. **PROJECTED** · Hypothetical loader prices only. No official score, 64-shot recovery, mutation result or best.zip.')
    put('## VERIFIED · Final raw chemistry')
    put('| Export | e₁ pre → final, mHa | e₂, mHa | E_gap, Ha | λ_eff | Strict gate |\n|---|---:|---:|---:|---:|---|')
    for key,c in curves.items():
        a,b=c['raw']['checks']
        put(f"| [{key}](exports/{key}.npz) | {a['e1_mHa']:.6f} → {b['e1_mHa']:.6f} | {b['e2_mHa']:.6f} | {b['E_gap']:.10f} | {b['lambda_eff']:.7f} | [FAIL](receipts/raw_{key}.json) |")
    put('')
    put('Each replay independently parsed the official FCIDUMP, evaluated the angle words and called verify.passes_accuracy. The strict gate also requires e₁ and e₂ ≤ 20.0 mHa and E_gap ≥ 3.914912 Ha. The pre-snap table already includes discrete one-body polish. The final table alternates #126 exact-manifold snapping and further protected polish. The two-body rows and W stayed fixed across this step.')
    put('## VERIFIED · Wave checkpoints')
    put('Each cell gives e₁ / e₂ in mHa. All branches share k0–k2. J1 and P2 share k3. The k3 alternatives use exactly the same six frozen batches. [Raw vector receipts](receipts/raw_waves.json) cover every saved wave.')
    put('| Branch | k0 | k1 | k2 | k3 | k4 | k5–7 |\n|---|---:|---:|---:|---:|---:|---|')
    for name in ['P1','J1','P2','B1']:
        cells=[]
        for i in range(5):
            k=f'{name}_k{i}'
            if k not in waves:cells.append('—');continue
            a=waves[k]['official']
            cells.append(f"[{a['error_1']*1000:.4f} / {a['error_2']*1000:.4f}](waves/{k}.npz)")
        put('| '+name+' | '+' | '.join(cells)+' | — |')
    put('')
    put('P1 locked B13/14, B11/12 and B9/10 at r12 L12. It stopped at k3 on e₁. J1 jointly refitted the one-body prefix and offsets, then restored the gap by scaling the offset-parallel W component. J1 tried another r12 L12 at B7/8 and P2 tried r16 L12. Both stopped on e₁ above 19.0 mHa. J1 also exceeded the 18.2 e₂ stop. No r20 or r24 pair was reached. B1 is a second k3 backup with a joint W, offset and continuous one-body fit. Its k4 was not attempted.')
    put('The extra [r12](receipts/J1_k4_joint.json) and [r16](receipts/P2_k4_joint.json) fixed-row CPU fits also missed the endgame entry limits of 18.5 / 17.8. The best e₁ from the r12 control was 18.6075 with e₂ of 18.5891. The r16 fit took no improving step. These auxiliary measurements used the packed target.')
    put('## Prefix trajectory · Corrected physical errors in mHa')
    put('[Interactive trajectory](trajectory.html) · [Data for all 180 stages](results.json)')
    put('| Stage | Newly fixed prefix total | J1 e₁ | J1 e₂ | B1 e₁ | B1 e₂ |\n|---:|---:|---:|---:|---:|---:|')
    for a,b in zip(*(c['trajectory'] for c in curves.values())):
        if 'e1' in a:
            assert a['locked']==b['locked']
            put(f"| {a['stage']} | {a['locked']:,} | {a['e1']:.4f} | {a['e2']:.4f} | {b['e1']:.4f} | {b['e2']:.4f} |")
    put('')
    put('Both runs recomputed the weight-eliminated Schur stiffness at every stage, selected only free prefix angles, and used #113 fine4 singleton packets on the last 3,206 angles. J1 ran projected #106 StageLM at every stage. B1 used #113 FP64 StageLM with up to 12 CG iterations at every stage. Each run also performed a separate #113 step at measurement stages. The starting fits differ, so this comparison does not isolate the effect of the solver.')
    for key,c in curves.items():
        s=c['statistics'];first=next(r for r in c['trajectory'] if r.get('e2',0)>20)
        put(f"- [{key}](receipts/{key}_trajectory.json) first measured e₂ above 20 at stage {first['stage']} with {first['locked']:,} words fixed. Its ordinary gap-corrected e₂ before extra one-body fitting was already {first['trials'][0][1]:.4f}. {s['accepted']} primary LM accepts, {s['extra113']} extra accepts, {s['lbfgs']:,} L-BFGS iterations during locking and {s['elapsed']:.1f} s through stage 180.")
    put('The reported checkpoints use the physical matrix after gap correction. The training objective used the tilted target. W refitting, two-body grid descent and final one-body discretization followed stage 180. Both runs preserved all 45,030 original pair words. The strongest early evidence against an offset-only explanation is that e₂ crossed 20 at the same measured stage before the extra one-body refit in both runs. B10, B12 and B14 retained M16 rank 12 and passed masks 9, 11 and 13 on every legal bank.')
    put('## Why another coefficient fit cannot recover these words')
    put('Numerical lower bounds in mHa apply to the exact final rows and groups. The one-body fit permits independent eigenvalues and arbitrary offsets. The last column also permits every group covariance to be any symmetric matrix. [Derivations and numerical checks](DERIVATION.md).')
    put('| Table | e₁ floor at fixed W | e₁ floor allowing W to vary | Relaxed e₂ minimum interval |\n|---|---:|---:|---:|')
    for key,c in curves.items():
        g=c['floors'];h=c['group_bound']
        put(f"| {key} | {g['e1_fixed_W']['optimistic_mHa']:.4f} | [{g['e1_free_W']['optimistic_mHa']:.4f}](receipts/{key}_floors.json) | [{h['lower_mHa']:.4f}–{h['upper_mHa']:.4f}](receipts/{key}_bound.json) |")
    put('')
    put('The #130 r12 k3 control ended at e₂ = 86.042 mHa. J1 reduced that to 33.532 mHa, still well over 20. Both the starting fits and the locking procedures changed. The improvement cannot be attributed to sign transport alone.')
    put('These are FP64 diagnostics for the completed tables. Other word assignments, including a different prefix with the same suffix, remain open. Track 2 required a successful Track 1 endgame. Track 3 required a raw pass. Neither condition was met.')
    put('## PROJECTED · Price sensitivity')
    put(f"At J1 k3’s partial λ_eff of {base:.8f}, Q = 405 and T_nl = 5,751, the strict limits are {thresholds['259195847.33']:,} CCX/pass to beat #129 and {thresholds['244000000']:,} to beat 244M. Using the proposed 292 / 160 / 211 gate prices per dense / r12 / r20 loader, k3 would cost 3,984 CCX and {scores['3']['hypothetical']:,.0f}. A hypothetical k6 would cost 3,690 CCX and {scores['6']['hypothetical']:,.0f}. No loader was compiled or scored.")
    put('## Provenance and resources')
    put(f"Native RTX 5050 Laptop. Peak allocated {peak['allocated_MiB']:.2f} MiB, reserved {peak['reserved_MiB']:.2f} MiB, allocator limit 2,600 MiB. Largest measured working set {maxrss:,} bytes. {peak['backoffs']} memory backoffs. Production GPU workers reported zero allocated and reserved bytes at cleanup. All runs used single-thread BLAS. No WSL, external PID inspection or uploads.")
    put(f"Across 13,500 boundary and random test rows, the largest absolute projector difference was {max(v['max_projector_abs'] for v in inv['gauge']):.3g}. The two prefix runs transported {sum(c['statistics']['positive_endpoints'] for c in curves.values())} positive endpoint roundings.") 
    put('Backward sign transport preserved the prefix projectors through half-turns, including +32 grid endpoints. Zero clipping. The one-body trellis reranked eight candidate bank labels with exact matched residuals and relaxed the free one-body prefix. The #126 handoff indexed the group and packed axes together, transposing the NumPy result. [Local copy](snap132.py) separates those lookups. Its packed tensor agreed with an independent construction on J1. The original source and official verifier remain untouched.')
    put('[Reproduction and failed pilot](REPRODUCE.md) · [Input hashes and gauge tests](receipts/invariants.json) · [Structured results](results.json) · [Full SHA-256 manifest](SHA256SUMS.txt)')
    put('| File | SHA-256 |\n|---|---|')
    put('| FCIDUMP | '+raw['pins']['FCIDUMP']+' |')
    for key,c in curves.items():put('| '+key+'.npz | '+c['raw']['checks'][1]['sha256']+' |')
    output='\n'.join(md)
    # Blank lines before prose, lists, headings and tables.
    lines=output.splitlines();clean=[]
    for line in lines:
        if clean and clean[-1] and line and not (line.startswith('|') and clean[-1].startswith('|')) and not (line.startswith('- ') and clean[-1].startswith('- ')):clean.append('')
        clean.append(line)
    Path('RESULTS.md').write_text('\n'.join(clean)+'\n',encoding='utf8')
if __name__=='__main__':main()

