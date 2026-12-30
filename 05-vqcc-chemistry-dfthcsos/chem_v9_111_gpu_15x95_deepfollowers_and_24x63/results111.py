# SPDX-License-Identifier: Apache-2.0
"""Assemble the replayed numerical ledger and concise handoff."""
from common import *
import subprocess
from audit111 import proof
def read(name):return json.loads(Path(name).read_text())
def main():
    raw=read('raw_replay.json')
    loader=read('loader_handoff.json')
    selected=read('selection.json')
    known={Path(c['file']).name:c for c in raw['checks']}
    assert set(known)==set(selected)==set(loader['exports'])
    exports={}; notes=[]
    for file in sorted(selected):
        info=selected[file]
        row=known[file]
        detail=loader['exports'][file]
        assert row['strict_pass'] and row['chemistry_pass']
        assert row['sha256']==info['sha256']==detail['sha256']==sha('exports/'+file)
        check=max(abs(info['screen'][k]-v) for k,v in row['metrics'].items())
        assert check<1.e-7 and detail['zero_carriers']==75
        assert info['terminal']==detail['terminal_structural_candidates']
        with np.load(Path('exports')/file) as z:
            assert proof(z['angle_words'])==detail['terminal_masks']
        exported=dict(**info,metrics=row['metrics'],ranks=row['ranks'],masks=detail['terminal_masks'],zero_carriers=75,strict_pass=True,chemistry_pass=True,
            reduced_transition_count=len(info['reduced']),deep_transition_count=len(info['deep']),max_screen_delta=check,
            max_ccx_per_pass={k:v['max_pass_ccx'] for k,v in row['resources']['thresholds'].items()})
        exports[Path(file).stem]=exported
        v=row['metrics']
        ranks=', '.join(f'B{j}={r}' for j,r in info['reduced'].items())
        z=', '.join('B'+str(k) for k in info['terminal']) or 'none'
        notes.append(f"| [{Path(file).stem}](exports/{file}) | {v['e1_mHa']:.9f} | {v['e2_mHa']:.9f} | {v['lambda_eff']:.9f} | {ranks} | {z} |")
    logs=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    names=[c for c in logs if c['kind']=='fit111']
    def read_inputs():
        src=ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'exports'
        source=ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'checkpoints'
        files=[src/('15_95_29_'+s+'.npz') for s in ('margin','compressed')]+[source/(s+'.npz') for s in ('15_95_29','24_63_24')]+[ROOT/f for f in ('M.npy','context.npz')]
        return {str(f):sha(f) for f in files}
    counts=sorted({len(z['reduced']) for z in exports.values()})
    depth=max(len(z['deep']) for z in exports.values())
    top=max(exports,key=lambda k:(len(exports[k]['deep']),len(exports[k]['terminal']),len(exports[k]['reduced']),-exports[k]['metrics']['lambda_eff']))
    continuous=read('continuous_replay.json')
    peakrss=max([r['rss_peak'] for r in logs]+[raw['peak_bytes'],continuous['peak_bytes']])
    free=read('release.json')
    resources=dict(cpu_working_set_peak_bytes=peakrss,gpu_allocated_peak_bytes=max(r.get('max_allocated',0) for r in logs),
        gpu_reserved_peak_bytes=max(r.get('max_reserved',0) for r in logs),release=free)
    cont=[r for r in logs if r['kind']=='phase24']
    cont15=[r for r in logs if r['kind']=='snapshot' and r['shape'][0]==15]
    trials=[r for r in logs if r['kind'] in ('stage','relaxed','relocked','bridge','fit111','begin111','tradeoff','run111','warm109','signed_check')]
    obj=dict(schema=1,chemistry='FeMoCo76o113e',gates=dict(max_e1_mHa=19.96,max_e2_mHa=19.96,max_lambda_eff=46.94,required_zero_carriers=75),
         shape=[15,95,29],A=1501,Q=405,T_nl=5751,inputs=read_inputs(),raw_hashes=raw['inputs'],exports=exports,
         total_exports=len(exports),distinct_reduced_counts=counts,max_deep_count=depth,deep_example=top,
         definition='Reduced counts include every noninitial M16 rank below 30. Deep counts include ranks at most 20. A rank-16 terminal must also have zero raw coefficients for masks 9, 11, 13.',
         hit_requested_deep_count=depth>=7,physical_ccx=None,physical_score=None,official_salts_run=False,uploads=0,
         continuous_verification=continuous,excluded_trial='q10_projection superseded by q10_safe_projection after a placement scratch buffer fix',numerical_trials=[x for x in trials if x.get('name') not in ('q10','q10_projection')],discarded_control='See REPRODUCE.md for source and rerun details',continuous15=cont15,continuous24=cont,resources=resources)
    save('results.json',obj)
    example=exports['15_95_29_F03_fit_trio20_0_1']
    p3450=example['metrics']['lambda_eff']*405*(5751+2*3450)
    limit240=example['max_ccx_per_pass']['240000000']
    limit244=example['max_ccx_per_pass']['244000000']
    controls=[r for r in names if r['name'] in ('target_retag_fourdeep1_3','fit_hy2_1_3','q7_projection','q9_projection','q10_safe_projection','target_high_q7_0','target_high_q2_3','bridge10_fit','bridge11_fit','n1_start','fz2_3','fit_one20_2_1','wc7_start','dN1_start','q3_projection','z7_projection')]
    lines=['<!-- SPDX-License-Identifier: Apache-2.0 -->','# Wave 3 · FeMoCo numerical handoff','',
      f"**{len(exports)} tables passed independent raw FCIDUMP replay. The deepest passing table had {depth} transitions of rank 20 or below.**",
      '', 'Seven deep transitions were not achieved. No circuit was compiled, so the physical CCX count and a score below 244M are unverified. No WSL, salt verification or uploads were used.',
      '', '## Candidate selection','',
      '- [Three deep edges](exports/15_95_29_F03_target_retag_three181_1.npz) has B10 and B12 at rank 20 and B14 at rank 18. The two errors are 19.203807 and 19.797839 mHa. This is the lowest sum of the three ranks among passing triples.',
      '- [Seven reduced transitions](exports/15_95_29_F07_fit_trio7_0.npz) has B10, B12 and B14 at rank 20, plus four rank-29 reductions. No savings are assigned to those four without a loader build.',
      '- [Seven reductions with a terminal pair](exports/15_95_29_F07_L12_dual7_close_0.npz) has B12 at rank 20 and B14 at rank 16. The other five reduced transitions have rank 29. All 281 observable terminal checks pass at B14.',
      '- [Mixed pair without extra checks](exports/15_95_29_F02_L12_fit_one20_2_1.npz) also satisfies the raw B14 masks, with 19.549412 and 19.919088 mHa.',
      '- [Four reduced transitions](exports/15_95_29_F04_target_retag_threeplus4_1.npz) has ranks 24, 20, 20 and 20. The closest four-rank-20 fit in the sector search missed the two-body cap by 0.162796 mHa.',
      '', 'The [rank map](ranks.html) shows selected examples. All 22 tables have individual proofs below. The independent audit checked 990,660 legal address, batch and split combinations and 6,139,090 parity relations.','',
      '## Seven-bit tables','',
      'Every row below meets the 19.96 mHa caps and the 46.94 normalization cap. All 75 top bits duplicate bit 5 at every legal address. F counts all noninitial transitions of M16 rank below 30. In particular, rank 26 and 28 transitions do not establish the rank-20 loader savings. L12 lists the rank-16 transitions whose raw low coefficients at masks 9, 11 and 13 vanish throughout the observed domain.',
      '', '| Export | e₁ (mHa) | e₂ (mHa) | λ_eff | Reduced M16 transitions | L12 |','|---|---:|---:|---:|---|---|',*notes,'',
      'The first four one-body banks, the mixed bank and the remaining high labels were eligible for new assignments. Within each 95-row sector, matching preserves the row-to-weight association. Min-plus trellises eliminate a free common label on chains. Terminal pairs additionally solve four-row parity groups. Grouped discrete steps evaluate changes in both residuals. The signed coefficient and offset fit uses gap retraction, followed by a fresh eigenvector assignment for selection.',
      '', '## Cost and verification boundary','',
      'For 1,501 addresses, 15/95/29 and a 128-wire loader, the official arithmetic gives Q = 405 and T_nl = 5,751. At p CCX per pass the cost would be λ_eff × 405 × (5,751 + 2p). The exact per-table thresholds appear in [results.json](results.json). Rank, the omitted masks and the arithmetic alone give no physical count.',
      '',f"For the three-rank-20 example, a hypothetical 3,450 CCX per pass gives {p3450:,.2f}. Strictly below 240M requires at most {limit240:,} CCX per pass and below 244M requires at most {limit244:,}. Neither budget has been demonstrated.",
      '', 'Each [raw replay](raw_replay.json) reparsed the packaged FCIDUMP and called the unmodified evaluate_dfthc_angle_words function. The [loader handoff](loader_handoff.json) reconstructs all legal differences at M8 and M16. Mask 13 has no full observation in the 13-row tail. The raw-mask tests cover 94 banks for masks 9 and 11 and 93 for mask 13. A separate [row check](handoff_check.json) reconstructs both splits and verifies the parities and ranks.',
      '', '## Search evidence','',
      'The margin input had e₂ = 19.256475664 mHa. This leaves 27.59 mHa² to the 19.96 mHa limit and 29.19 mHa² to 20 mHa. The earlier 11/127/37 grid in #98 reported 17.420036102 mHa after its joint refit. Its squared slack to 20 mHa was 96.54 mHa². The continuous errors alone did not predict these rounded margins.',
      '', 'Selected unsuccessful diagnostics use the packed target during training. These numbers do not have export replay status.','',
      '| Checkpoint | e₁ (mHa) | e₂ (mHa) | λ_eff |','|---|---:|---:|---:|']
    for z in controls:
        if not z['ok']:lines.append(f"| {z['name']} | {z['e1_mHa']:.6f} | {z['e2_mHa']:.6f} | {z['lambda_eff']:.7f} |")
    lines+=['','## Continuous work','']
    if cont15:
        k=min(cont15,key=lambda a:a['e_c_mHa'])
        lines.append(f"The lowest continued 15/95/29 result was {k['e_c_mHa']:.9f} mHa at λ_eff {k['lambda_eff']:.9f}. It missed the normalization budget.")
    if cont:
        k=min(cont,key=lambda a:a['e_c_mHa'])
        lines+=['',f"24/63/24 started at 13.471874613 mHa. The lowest continued error was {k['e_c_mHa']:.9f} mHa at λ_eff {k['lambda_eff']:.9f}."]
        ok=[x for x in cont if x['lambda_eff']<=46.97]
        if ok:
            k=min(ok,key=lambda a:a['e_c_mHa'])
            lines.append(f"The best checkpoint within λ_eff 46.97 gave {k['e_c_mHa']:.9f} mHa at {k['lambda_eff']:.9f}.")
        if not any(z['e_c_mHa']<=12.7 for z in ok):lines.append('The 12.7 mHa trigger for another seven-bit lock was not reached. The two other warm starts from #109 gave 18.421386 mHa for 26/63/20 and 16.783462 mHa for 16/95/26 on the packed target. Interpolating the final two 24/63/24 checkpoints yielded no qualified improvement.')
    lines+=['','[Continuous replay](continuous_replay.json) checks the selected 24/63/24 runs against a separate FCIDUMP parse with the vector evaluator. These are continuous coefficients, with no seven-bit loader attached. The saved [normalization-qualified checkpoint](checkpoints/24_63_24.npz) is available for further work.','', '## Resource record','',f"The measured process peak was {peakrss:,} bytes of working set. Peak GPU allocation was {resources['gpu_allocated_peak_bytes']/2**20:.1f} MiB. The board read {free['used_MiB']} MiB after the last GPU process. [Reproduction steps](REPRODUCE.md) and [input and result hashes](results.json) accompany the tables.",'']
    Path('RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(len(exports),counts,depth,top)
if __name__=='__main__':main()
