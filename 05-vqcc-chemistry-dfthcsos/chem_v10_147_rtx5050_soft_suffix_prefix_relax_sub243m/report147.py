# SPDX-License-Identifier: Apache-2.0
"""Regenerate the end-of-run ledger from the raw replay and the verified circuits."""
from check147 import *
import csv
def design(row):
    if 'layout' not in row:return '—'
    return ' '.join(f'B{k}·'+(f'L{L}' if L<15 else f'm{m}') for k,(m,L) in sorted(row['layout'].items(),key=lambda z:int(z[0])))
def run():
    rows=validate_all()
    by={r['tag']:r for r in rows}
    verified,win,archive=release_all()
    standalone=read('bank/receipts/archive147.json')
    assert standalone['zip_sha256']==archive['sha256']
    assert standalone['matched_compiled_result'] and standalone['verified']['score']==win['score']
    assert standalone['verified']['submission_sha256']==win['family_sha256']
    score=win['score'];name=win['name']
    ref=read(next(ROOT.parent.glob('chem_v10_144_rtx5050_*'))/'official.json')
    assert ref['status']=='PASS'
    baseline=ref['score'];public=243730000
    maxpass={str(target):math.ceil((target/(405*win['lambda_eff'])-6245)*.5)-1 for target in [255000000,250000000,248000000,243730000]}
    devices=[dict(log=p.as_posix(),**read(p)) for p in sorted(Path('receipts').glob('device_*.json'))]
    history=[];damaged=0
    for p in [Path('runs/events.jsonl'),Path('runs_resume/events.jsonl')]:
        if not p.exists():continue
        for line in p.read_bytes().splitlines():
            try:history.append(json.loads(line))
            except ValueError:damaged+=1
    assert all(r['peak_used']<=2000<<20 and r['min_free']>=2400<<20 and r['peak_rss']<=1100000000 for r in devices)
    screens={p.name:read(p) for p in sorted(Path('receipts').glob('*.screen.json'))}
    for path,group in screens.items():
        assert {(r['spec'][1],r['spec'][2]) for r in group}=={(16,12),(16,13),(16,14),(16,15),(18,15),(20,15),(22,15)}
        assert all(r['mode']=='prev_only' and r['m16']<=r['spec'][1] for r in group)
    device_receipt=Path('receipts/final_nvidia_smi.txt')
    import re
    observation=device_receipt.read_text() if device_receipt.exists() else ''
    reading=re.search(r'(\d+)MiB\s*/\s*(\d+)MiB',observation)
    idle=bool(reading and int(reading.group(1))==0 and 'No running processes found' in observation)
    resources=dict(idle_observed_after_release=idle,device_log='receipts/exit_samples.csv',devices=devices,logged_cuda_peak_bytes=max(a.get('max_reserved',0) for a in history),max_sampled_device_used_bytes=max(d['peak_used'] for d in devices),min_sampled_device_free_bytes=min(d['min_free'] for d in devices),max_gpu_process_rss_bytes=max(d['peak_rss'] for d in devices),max_raw_or_compiled_rss_bytes=max(max(e['peak_rss'] for e in verified),max(e['peak_rss'] for e in rows)),truncated_log_lines=damaged)
    resources['max_raw_or_compiled_rss_bytes']=max(resources['max_raw_or_compiled_rss_bytes'],standalone['peak_rss'])
    resources['history']='receipts/history147.json'
    resources['interrupted_workers']=[57348,21924]
    resources['full_interval_device_peak_certified']=False
    resources['remaining_fits_on_cpu']=True
    resources['final_total_used_mib']=int(reading.group(1)) if reading else None
    assert resources['max_raw_or_compiled_rss_bytes']<=240000000
    for e in rows:
        rec=receipt(e['tag'])
        e['raw_metrics']=rec['metrics']
        e['T_nl']=rec['resources']['T_nl']
        e['Q_assuming_128']=rec['resources']['Q']
        e['layout_text']=design(e)
        if 'followers' in e:
            trial=read(e['receipt'])['trial']
            e['backend']=trial.get('backend','GPU prefix plus coupled fit' if e['method'] in ('bank','prev_only','prefix') else 'CPU refit')
            e['fit_mode']=trial['mode']
            e['projected_ccx']=279+(14-e['followers'])*270+sum({12:176,13:185,14:194}.get(L,125+5*m) for m,L in e['layout'].values())
            e['projected_score']=e['lambda_eff']*405*(e['T_nl']+2*e['projected_ccx']) if e['passed'] else None
        e['official_runs']=[v['name'] for v in verified if v['submission_npz_sha256']==e['sha256']]
    chains=sorted([r for r in rows if r['method'] in ('deep','branch','snap','prev_only') or r['tag'].startswith(('B14_','cpualt'))],key=lambda r:(r['shape'][2],r['followers'],r['tag']))
    islands=sorted([r for r in rows if r['method']=='bank' and r['followers']>=9],key=lambda r:(r['shape'][2],r['followers'],r['tag']))
    assert len(islands)==12 and not any(r['passed'] for r in islands)
    longest={v:max(r['followers'] for r in chains if r['shape'][2]==v and r['passed']) for v in (35,37)}
    passes=[e for e in rows if e['passed'] and e['method']!='seed']
    assert win['lambda_eff']==by['floor100_3']['lambda_eff']
    assert win['score']<baseline and win['stalls_or_evictions']==0
    assert all(sha(ROOT/e['path'])==e['sha256'] for e in rows)
    # Entries for measurements that were actually taken. No inactive projection inherits an official score.
    summary=dict(problem='FeMoCo76o113e / dfthcsos',run=147,verification='Windows',best=win,zip=archive,
        baseline_144=baseline,improvement=baseline-score,public_target_supplied=public,public_gap=score-public,target_248M_gap=score-248000000,
        integer_pass_budgets_at_winner_lambda=maxpass,all_compiled=verified,raw_inputs=receipt('base35')['inputs'],raw_replays=len(rows),passing_exports=len(passes),
        r2l_max_passing_followers=longest,gpu_and_cpu=resources,tests=rows,screened_projections=screens,sources=read('receipts/sources147.json'),final_device_receipt=device_receipt.as_posix() if reading else None,
        constraints=['11 eligible suffix locations B4 through B14','B3 is a dense reference frozen with B4','no 12-follower experiment with a compressed B3'],
        recovery='One interrupted run left a partial event log. The complete compiler manifest supplied the family receipt. The terminal mutation tests and the official check finished after resumption.')
    summary['checks']={'independent_rank_and_gauge':True,'complete_raw_coverage':True,'archive_all_members_verified':True,'screened_layout_specs':sum(map(len,screens.values()))}
    summary['independent_zip_verification']=standalone
    summary['screening_note']='Estimated loader costs are from the screening model. Only all_compiled contains official scores.'
    summary['passing_right_to_left_trials']=[e['tag'] for e in chains if e['passed']]
    save('results.json',summary)
    with open('trials.csv','w',encoding='utf-8-sig',newline='') as f:
        keys=['tag','method','backend','C','passed','e1_mHa','e2_mHa','lambda_eff','E_gap','Lambda','layout_text','projected_ccx','projected_score','official_runs','sha256','path','raw']
        writer=csv.DictWriter(f,keys,extrasaction='ignore');writer.writeheader()
        for e in rows:writer.writerow(dict(e,C=e['shape'][2],official_runs=' '.join(e['official_runs'])))
    lines=[];put=lines.append
    put('# FeMoCo76o113e · V10 #147\n')
    put(f"**Windows PASS · {score:,.2f}** on 11/127/35. Lower is better. The result improves on #144 ({baseline:,.2f}) by **{baseline-score:,.2f}**. It remains {score-248000000:,.2f} above 248M and {score-public:,.2f} above the supplied 243.73M target.\n")
    put(f"Raw FCIDUMP gave **e1 {win['e1_mHa']:.12f} mHa**, **e2 {win['e2_mHa']:.12f} mHa**, **λ_eff {win['lambda_eff']:.12f}** and E_gap {win['E_gap']:.12f} Ha. Both errors must be at most 20 mHa. The walks use {win['walk_qubits']} qubits and {win['T_nl']:,} fixed Toffolis. All 15 angle loaders fit in {win['max_loader_qubits']} qubits.\n")
    put(f"**The winning table kept every H1 word and tree edge unchanged.** It uses m20 followers at B4, B5, B7 and B8 and L12 rank-16 followers at B10, B12 and B14. Refitting W and H2_I lowered λ_eff from {by['H135']['lambda_eff']:.12f}. The expected loader cost stayed at {win['expected_ccx_pass']:,.0f}. The zero-stall compiler delayed two low functions at B0, retained two quadratic controls and finished with four terminal bridges and two conditional CCZ operations.\n")
    put(f"[Submission](best.zip) · [Raw replay]({win['raw']}) · [Loader manifest]({win['compile_manifest']}) · [Fault tests]({win['native']}) · [Official result](official.json) · [All trials](trials.csv) · [Full ledger](results.json) · [Hashes](SHA256SUMS.txt)\n")
    put(f"ZIP SHA-256 \x60{archive['sha256']}\x60  \nTable SHA-256 \x60{win['submission_npz_sha256']}\x60  \nOfficial family SHA-256 \x60{win['family_sha256']}\x60  \nFCIDUMP SHA-256 \x60{summary['raw_inputs']['FCIDUMP']}\x60\n")
    put('## Circuit verification\n')
    put('The [standalone ZIP check](bank/receipts/archive147.json) extracted exactly 19 files into a fresh directory. The original Windows verifier reproduced the score, resource counts, chemistry metrics and family hash without any compiler side files.\n')
    put(f"The winner has {win['ccx']:,} unconditional CCX gates and {win['ccz_if']} conditional CCZ gates per pass. The expected cost is {win['expected_ccx_pass']:,.1f} CCX equivalents. The four native batches measured {win['measured_native_ccx_pass']:,.9f}, and the official empty-salt run measured **{win['observed_ccx_pass']:,.12f}**. The official score uses this last value. At unchanged λ_eff and fixed costs, 248M allows at most {maxpass['248000000']:,} whole CCX per pass and 243.73M allows {maxpass['243730000']:,}.\n")
    put(f"Native Kickmix checked both directions on all 1,473 addresses with 64 shots per address per direction, in four groups of 16. The full family recovered every word. There were zero word, phase, scratch and selection errors, zero Z_POW, zero cache stalls and zero follower evictions. All {win['symbolic_mutations_rejected']} symbolic mutations and 30 native terminal faults were rejected. The unmodified Windows verifier checked {win['shots']:,} shots. No upload or external certification was performed.\n")
    put('| Family | Raw e1 mHa | Raw e2 mHa | λ_eff | Measured CCX/pass | Stalls | Windows score |\n|---|---:|---:|---:|---:|---:|---:|')
    for v in sorted(verified,key=lambda z:z['score']):
        put(f"| [{v['name']}]({v['official']}) | {v['e1_mHa']:.9f} | {v['e2_mHa']:.9f} | {v['lambda_eff']:.9f} | {v['observed_ccx_pass']:.9f} | {v['stalls_or_evictions']} | {v['score']:,.2f} |")
    put('\nThe fixed12_2_0 trial passed the official check with five B0 stalls. Only zero-stall runs were eligible for final selection. Loaders were compiled against the same angle words and edges and checked again against each selected submission.\n')
    put('| Batch | Engine | CCX | CCZ_IF | Q | Rejected mutations |\n|---|---|---:|---:|---:|---:|')
    for b in win['loaders']:
        put(f"| B{b['batch']} | {b['engine']} | {b['ccx']} | {b['ccz_if']} | {b['qubits']} | {b['mutations_rejected']} |")
    put('\n## Search results\n')
    put(f"Fresh raw replay covered {len(rows)} tables, including six inputs. {len(passes)} exported tables passed. The [on-disk audit](receipts/audit147.json) checks input hashes, parity, frozen reference and follower words, mixed ranks and active low dimensions. The chemistry checks use the original FCIDUMP and fixed shifts. Only families in the circuit table have official scores.\n")
    def table(group,layout=False):
        put('| Table | C | e1 mHa | e2 mHa | λ_eff | Gate |'+(' Followers | Projected CCX/pass |' if layout else ''))
        put('|---|---:|---:|---:|---:|---|'+('---|---:|' if layout else ''))
        for e in group:
            branch='pass' if e['passed'] else 'miss'
            put(f"| [{e['tag']}]({e['path']}) | {e['shape'][2]} | {e['e1_mHa']:.12f} | {e['e2_mHa']:.12f} | {e['lambda_eff']:.12f} | [{branch}]({e['raw']}) |"+(f" {design(e)} | {e['projected_ccx']} |" if layout else ''))
        put('')
    put('### Inputs and exact preprocessing\n')
    put('The edge order used the dependency-constrained followers.reorder heuristic and the #98 five-lane sign gauge. All vectors agreed with the original rays to within 5 × 10⁻¹⁶ in absolute overlap error. The stiffness order is subject to the tree dependencies. Reordering preserved both errors within 10⁻⁷ mHa.\n')
    table([e for e in rows if e['method'] in ('seed','reorder')])
    put('### Warm starts and near-miss recovery\n')
    put('H2B3 and H4full already use B2 as a reference. Only B0 and B1 could change. H1 additionally allowed B2. The GPU attempts applied v9_lock to the free columns, then discrete sweeps, one-body absorption and coupled fits with 12× one-body weighting. The second version transported the original offset fit across the basis change. The constrained regrow98 variant accepted proposals only on unlocked columns. Neither near-miss passed. The table shows the best exported attempt for each method and seed by worst error, then λ_eff.\n')
    warm=[]
    for seed in ['H2B335','H4full35','H135','H4full37']:
        for method in ('prefix','regrow','fixed'):
            group=[e for e in rows if e['method']==method and e.get('source')=='inputs/'+seed+'.npz']
            if group:warm.append(min(group,key=lambda e:(max(20,e['e1_mHa'],e['e2_mHa']),e['lambda_eff'])))
    table(warm)
    put('### Right-to-left waves\n')
    put(f"The 35-copy chain reached **{longest[35]} followers**. The 37-copy chain reached **{longest[37]}**. B14 used a two-batch coset93 projection. Subsequent projections changed only the new left endpoint. Both endpoints of every existing transition stayed frozen during all subsequent fits. The first screen considered L12, L13, L14 and m16, m18, m20, m22. A shortlist received full refits, so a failed wave does not prove infeasibility.\n")
    put('Each row lists the full measured layout. L12 here has mixed rank 16. Angle costs for uncompiled tables are estimates using 279 at B0, 270 per other dense leader, 176 per L12 and 215, 225 or 235 per m18, m20 or m22. These estimates use the screening model. The JSON ledger recalculates projections from the selected λ_eff, including for the deeper refits.\n')
    table([r for r in chains if r['passed']],True)
    put('#### Unsuccessful right-to-left and recovery attempts\n')
    table([r for r in chains if not r['passed']],True)
    put('The 35-copy chain passed B9 at m22 after a fixed-assignment continuation and at m20 after one further fit. The 37-copy chain passed B8 at m22 after a one-body refit. Both runs retained the earlier endpoints. The final 35-copy B8 and 37-copy B7 screens compared all seven rank and low-dimension choices. In each, m22 had the lowest two-body projection error. A six-stage CPU relaxation and further one-body fits missed the gates. The 35-copy continuation used the m22 B9 table because it had more two-body margin. These last CPU results and the second B8 seed on 37 copies are distinct from the main GPU experiments. See [35-copy screen](receipts/final35b8.screen.json) and [37-copy screen](receipts/final37b7.screen.json).\n')
    put('### Joint bank assignments\n')
    put('All twelve tested 9–11-follower layouts missed chemistry. B4 through B14 contain eleven eligible follower positions. A twelfth would require compressing B3 or an earlier batch, which would violate the specified suffix boundary. B3 stays a full-price leader. When B4 is locked, B3 becomes its frozen reference, leaving B0–B2 for relaxation. The long-chain version uses a shared row syndrome and disjoint islands, so the exact mix differs from the overlapping examples. S9 uses three three-link chains. S9mix ends with two L12 islands. S10 ends with a single L12 island. S11 uses a single chain at the stated rank, with m20 as the default.\n')
    table(islands,True)
    put('### All passing fixed-word refits\n')
    table(sorted([e for e in rows if e['method']=='fixed' and e['passed']],key=lambda e:e['lambda_eff']))
    put('## Runtime and evidence limits\n')
    put('[Input hashes](receipts/sources147.json) cover six seeds and twelve source or numerical dependencies. The [event index](receipts/history147.json) identifies the interrupted record and the [merged log](receipts/search_history147.jsonl) contains only complete events.\n')
    put(f"During the monitored worker intervals, peak sampled device use was {resources['max_sampled_device_used_bytes']/2**20:.2f} MiB and minimum free memory was {resources['min_sampled_device_free_bytes']/2**20:.2f} MiB. The largest logged PyTorch reservation was {resources['logged_cuda_peak_bytes']/2**20:.2f} MiB. The largest recorded GPU worker working set was {resources['max_gpu_process_rss_bytes']:,} bytes. The largest recorded working set across raw replay and the three compiled families was {resources['max_raw_or_compiled_rss_bytes']:,} bytes per process. Device readings are samples. Other GPU users were left untouched. TF32 was disabled and the four requested CPU thread limits were one.\n")
    put('An interruption left a truncated event log, a blank duplicate circuit receipt and a blank B8 screening file. The surviving complete native manifest matched all 15 circuit hashes. The duplicate receipt was reconstructed, then the native fault tests and official verification completed. The truncated event log is retained separately from the resumed worker’s log. The resumed GPU worker stopped after its first complete B8 refit and before exporting its second. No release event was recorded for that worker. Subsequent device readings showed another process. The saved peak samples cannot certify a device-wide maximum during that transition. The final fits ran on CPU. No external process was stopped.\n')
    if idle:put('The [post-run NVIDIA receipt](receipts/final_nvidia_smi.txt) shows 0 MiB used and no running processes. The [exit readings](receipts/exit_samples.csv) record the wait for other activity to clear.\n')
    elif reading:put(f"All #147 CUDA processes had exited. The [final NVIDIA receipt](receipts/final_nvidia_smi.txt) showed {int(reading.group(1)):,} MiB in use by other activity. A final device-wide 0 MiB reading could not be confirmed. The [last idle check](receipts/idle147.csv) preceded the resumed run. The [exit readings](receipts/exit_samples.csv) cover the wait after our worker stopped.\n")
    else:put('A final 0 MiB reading is pending. See [device readings](receipts/exit_samples.csv).\n')
    put('[Reproduction notes](REPRODUCE.md) · [Source and output checksums](SHA256SUMS.txt)')
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(name,score,archive['sha256'],len(rows),len(passes),longest,guard140.peak_rss_bytes(),flush=True)
if __name__=='__main__':run()
