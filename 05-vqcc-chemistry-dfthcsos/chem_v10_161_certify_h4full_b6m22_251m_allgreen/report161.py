# SPDX-License-Identifier: Apache-2.0
from run161 import *
from decimal import Decimal
import csv,zipfile,hashlib
vd=root/'verify_logs'
def read(key):return json.loads((vd/(key+'.json')).read_text())
s=read('summary')
sel=read('selected'); inp=read('raw_input')
old=Decimal('255449772.34824422')
baseline=json.loads((g.DIR_148/'verify_logs/summary.json').read_text())
assert baseline['certification']=='CERTIFIED' and baseline['salts_passed']==3 and baseline['ccx_per_pass']==3596
assert Decimal(str(baseline['score']))==old
assert g.sha256_file(g.DIR_148/'release/best.zip')==baseline['best_zip_sha256']
cert=Decimal(str(s['score']))
diff=cert-old
pct=100*diff/old
walk=int(s['walk_toffoli'])
ccx=s['ccx_per_pass']
win=read('windows')
checks=read('independent_zip_audit')
build=read('build')
fresh=read('clean_rebuild')
family=read('family')
native=read('native_faults')
pins=json.loads(Path('src/pins.json').read_text())
structure=read('structure')
assert all(c['status']=='PASS' for c in [win,checks,build,fresh,native,s])
assert (s['certification'],s['salts_passed'],s['verified_shots'],s['reported_errors'])==('CERTIFIED',3,282816,0)
assert len(set(e['seed_hex'] for e in s['runs']))==3
assert len(set(e['salt'] for e in s['runs']))==3
assert s['peak_rss_kib']<=983040
assert g.sha256_file('release/best.zip')==s['best_zip_sha256']==fresh['rebuilt_zip_sha256']==checks['zip_sha256']
assert g.sha256_file('source.zip')==s['source_zip_sha256']==fresh['source_zip_sha256']
assert s['byte_identical_members']==19 and s['zip_byte_identical'] and fresh['source_zip_self_reproduced']
assert s['submission_sha256']==win['submission_sha256']==family['submission_or_family_sha256']==native['submission_sha256']==pins['submission_sha256']
assert abs(s['score']-win['score'])<.01 and s['qubits']==win['num_qubits']==405 and 6245+ccx*2==walk
assert family['verified'] and family['shots_per_addr_per_dir']==64 and family['total_ccz_if']==0
assert s['transitions']==44190 and s['mutations_rejected']==315 and s['extra_tail_faults_rejected']==30
assert native['native_faults_rejected']==30 and native['clean_word_errors']==0
assert family['expected_one_way_pass']==family['observed_mean_one_way_pass']==ccx
assert s['z_pow']==s['hmr_residual']==s['scratch_leaks']==s['selection_errors']==s['word_errors']==0
assert s['angle_word_sha256']==sel['angle_sha256']==inp['angle_sha256']
assert sel['tree_sha256']==inp['tree_sha256']
assert sel['sha256']==s['input_sha256']==g.sha256_file('release/submission.npz')
assert inp['sha256']==g.sha256_file(source)
original=g.SOTA_DIR/'chem_rescue_neon3_followers_sub243m/runs/11_127_35_H4full_B8L15_B6m22_winner/best.npz'
assert g.sha256_file(original)==inp['sha256']
assert sel['lambda_eff'] < inp['lambda_eff'] and max(sel['error_1'],sel['error_2'])<=.019995
for k in ('lambda_eff','error_1','error_2','E_gap','Lambda'):assert abs(s['metrics'][k]-sel[k])<1e-8
peak=[json.loads(line) for line in Path('logs/peak.jsonl').read_text().splitlines()]
preflight=[q for q in peak if 'preflight' in q]
assert len(preflight)==1 and preflight[0]['peak_rss_bytes']==90034176
assert all(q.get('preflight') or (q['flags']&4 and q['ws_cap_bytes']<=220000000) for q in peak)
pk=max(q['peak_rss_bytes'] for q in peak)
assert pk<=240000000 and limit.check()['peak_rss_bytes']<pk
rows=[]
for k,chosen in enumerate(pins['loaders']):
    record=json.loads(Path(chosen['receipt']).read_text())
    stats=record['verify']
    assert stats['verified'] and stats['shots_per_addr_per_dir']==64 and stats['mutations_rejected']>=11
    assert stats['qubits']<=128 and stats['z_pow']==0 and not any(stats[x+'_errors'] for x in ('word','selection','phase','scratch'))
    assert stats['sha256']==g.sha256_file(f'release/angle_k_{k}.kmb')==family['records'][k]['sha256']==chosen['sha256']
    trials=[json.loads(p.read_text()) for p in Path('build').glob(f'*/b{k}.json')]
    deep=[t for t in trials if t['deep']]
    assert deep,k
    assert chosen['ccx']==min(t['meta']['expected_one_way'] for t in trials)
    assert chosen['ccx']==s['per_loader'][k]
    rows.append(dict(**chosen,structure=structure[k],qubits=stats['qubits'],mutations=stats['mutations_rejected'],deep_costs=[t['meta']['expected_one_way'] for t in deep],chosen_deep=record['deep']))
assert sum(t['ccx'] for t in rows)==ccx
assert s['verifier_sha256_before']==s['verifier_sha256_after']==g.sha256_file(g.VERIFIER_DIR/'dfthcsos/verify.py')
effect_ccx=Decimal(str(baseline['metrics']['lambda_eff']))*(ccx-3596)*2*405
s.update(baseline148_sha256=baseline['best_zip_sha256'],ccx_effect_at_baseline_lambda=float(effect_ccx),lambda_effect_at_new_cost=float(diff-effect_ccx),peak_windows_rss_bytes=pk,windows_ws_cap_bytes=217997312,aborted_import_probe=preflight[0],
         windows_score=win['score'],windows_status=win['status'],windows_verified_shots=win['verified_shots'],
         fixed_word_polish=dict(original=inp,selected=sel),compiler_sha256=g.sha256_file(comp/'v10_hybrid_compile_v159.py'),
         baseline_beaten=diff<0,score_change_vs_148=str(diff),score_change_percent_vs_148=float(pct),
         loader_details=rows,deep_batches_verified=15,single_loader_mutations_rejected=sum(t['mutations'] for t in rows),
         break_even_lambda_eff=float(old/(walk*405)),max_ccx_to_beat_148=int((float(old)/405/s['metrics']['lambda_eff']-6245)/2))
g.safe_dump_json(vd/'summary.json',s)
m=s['metrics']
table='\n'.join(f"| B{x['k']} | {x['structure']['m']} | {x['structure']['L']} | {x['engine']} | {x['ccx']} | {x['qubits']} | {x['mutations']} |" for x in rows)
runs='\n'.join(f"| {r['salt'] or '(empty)'} | {r['status']} | {r['verified_shots']:,} | {r['rss_kib']:,} | {r['score']:,} |" for r in s['runs'])
text=f"""<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo 161 · 11/127/35 · H4full B8L15 B6m22

**CERTIFIED locally, 3/3 PASS under Ubuntu WSL.** The score was **{cert:,}** at {ccx:,} CCX per pass, {walk:,} walk Toffolis and 405 qubits. Lower scores win. This is {abs(diff):,} ({abs(pct):.6f}%) {'above' if diff>0 else 'below'} #148 at {old:,}. The candidate saved {3596-ccx} CCX per pass. At #148's λ_eff the lower circuit cost saves {abs(effect_ccx):,.2f} points. At the new circuit cost the increase in λ_eff adds {diff-effect_ccx:,.2f} points. The measured λ_eff requires at most {s['max_ccx_to_beat_148']} CCX per pass to beat #148. At the measured circuit cost, λ_eff must be below {s['break_even_lambda_eff']:.10f}.

| Salt | Status | Verified shots | Peak KiB | Score |
|---|---|---:|---:|---:|
{runs}

The three serial invocations used the unmodified Google verifier, three distinct derived seeds, 64 shots per address covering both directions and 282,816 verified shots in total. No errors were reported. The hashes of the release and official files matched before and after the runs. The separate Windows official run passed at {win['score']:,} for 94,272 shots. No upload was made.

## Fixed-word replay

| Raw FCIDUMP | e1 (mHa) | e2 (mHa) | E_gap (Ha) | Λ | λ_eff |
|---|---:|---:|---:|---:|---:|
| Original | {inp['error_1']*1000:.12f} | {inp['error_2']*1000:.12f} | {inp['E_gap']:.12f} | {inp['Lambda']:.12f} | {inp['lambda_eff']:.12f} |
| Selected | {m['error_1']*1000:.12f} | {m['error_2']*1000:.12f} | {m['E_gap']:.12f} | {m['Lambda']:.12f} | {m['lambda_eff']:.12f} |

Both raw evaluations passed with gap in domain. The coupled CPU optimization varied W and H2_I. Allowing a slightly larger gap gave both residuals room to pass the stricter 19.995 mHa polish cutoff. Only those two NPY entries changed. All angle words and tree edges are byte-identical. The original, selected and three WSL receipts are in verify_logs.

## Compiled transitions

#159 classified all batches as car5_random. The five parity columns match across batches and are constant within each 16-address bank. The actual input has six followers at B3, B4, B8, B10, B12 and B14, plus one soft leader at B6. B7, B9, B11 and B13 are dense. The 3,495 target was missed by {ccx-3495} CCX. The counts are achieved costs for these circuits. No optimality claim is made.

| Loader | M16 rank | L | Engine | CCX | Width | Mutations rejected by single-loader test |
|---|---:|---:|---|---:|---:|---:|
{table}

All 15 batches underwent the #159 deep search. The selected schedules and their source receipts are listed in src/pins.json. The family check used four sets of 16 shots per address per direction, with zero word, selection, scratch or phase failures and zero Z_POW or conditional CCZ gates. The independent ZIP audit verified all 44,190 directed address transitions and rejected 315 symbolic mutations and 30 additional last-address faults. The native Kickmix tests separately rejected 30 injected faults.

## Reproduction and limits

The isolated build matched all 19 release members and the entire ZIP byte for byte. It also reproduced the source archive. See src/REPRODUCE.md for the fixed-schedule build and the WSL invocation.

Windows peak RSS was {pk:,} bytes. An initial import-only probe detected a dependency resetting the working-set ceiling to 247,996,416 bytes and stopped at 90,034,176 bytes RSS before any compilation. A local alias then enforced a requested 218,000,000-byte limit (217,997,312 after page rounding). The compiler and verifier workers checked the hard maximum after imports. WSL peak process RSS was {s['peak_rss_kib']:,} KiB ({s['peak_rss_mib']:.6f} MiB) via GNU time -v under a 912 MiB systemd limit.

| Artifact | SHA-256 |
|---|---|
| release/best.zip | {s['best_zip_sha256']} |
| source.zip | {s['source_zip_sha256']} |
| Original NPZ | {inp['sha256']} |
| Selected NPZ | {sel['sha256']} |
| Official submission digest | {s['submission_sha256']} |
| Official verify.py | {s['verifier_sha256_before']} |
| Official FCIDUMP | {s['official_sha256'].get('FeMoCo76o113e.fcidump',g.sha256_file(g.VERIFIER_DIR/'dfthcsos/FeMoCo76o113e.fcidump'))} |
| Hybrid compiler | {s['compiler_sha256']} |
"""
Path('RESULTS.md').write_bytes(text.encode())
print('Report checked',s['certification'],s['score'],pk)


