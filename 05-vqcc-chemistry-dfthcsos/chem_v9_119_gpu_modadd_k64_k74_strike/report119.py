# SPDX-License-Identifier: Apache-2.0
"""Build full-precision evidence ledger and readable reports."""
from replay119 import selected,label
from telemetry119 import *
def read(path):return json.loads(Path(path).read_text())
def main():
    events=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines() if line.strip()]
    raw=read('replay_continuous.json')
    audit=read('audit119.json')
    cases=selected()
    attempts=[read(f) for f in sorted(Path('checkpoints').glob('*.json'))]
    rows={r['tag']:r for r in raw['checks']}
    assert len(rows)==36 and {r['sha256'] for r in raw['checks']}=={r['sha256'] for r in cases}
    best=min(cases,key=lambda d:d['e2_mHa'])
    m=rows[best['tag']]['metrics']
    gate=read('gate.json')
    tr0=next(a for a in attempts if a['tag'].endswith('_extra'))['trace']
    stats=report(events)
    trials=[read(f) for f in sorted(Path('checks').glob('*.json'))]
    words=read('replay_words.json')
    exports={Path(r['file']).stem:r for r in read('raw_replay.json')['checks']}
    evidence=dict(stage1=gate,stage2='NOT TRIGGERED',stage3='RUN',cases=cases,experiments=attempts,continuous=raw,
         fallbacks=trials,word_replay=words,exports=exports,resources=stats,audit=audit,events=events,
         handoff=read('handoff_check.json'),leader_costs='Inherited 3603 only for identical #100 words and tree. Projection only.')
    winner=min(exports.values(),key=lambda x:x['metrics']['lambda_eff'])
    lead=winner['metrics']
    eff=lead['lambda_eff']
    pmax=math.ceil((244000000/(405*eff)-6439)/2)-1
    score=lambda v:405*eff*(6439+2*v)
    source=np.load(Path('checks/import100.npz'))
    q0=source['angle_words']
    q=np.load(winner['file'])['angle_words']
    assert all(r['words_sha256']==winner['words_sha256'] for r in exports.values())
    diff=np.count_nonzero(q!=q0,axis=1)
    assert diff[76:].sum()==1 and np.array_equal(q[:,15:],q0[:,15:])
    evidence['fallback_summary']=dict(best=winner['file'],same_words=True,followers=winner['terminal'],rank20=[j for j,z in enumerate(winner['ranks']['M16']) if z==20],changed_one_body_words=int(diff[:76].sum()),changed_two_body_words=int(diff[76:].sum()),T_nl=6439,Q=405,max_pass_for_244M=pmax,projection_at_limit=score(pmax),one_more=score(pmax+1),historical_cost_scenario=score(3603),compiled=False)
    assert score(pmax)<244e6<=score(pmax+1)
    assert all(not r['passed'] for r in trials if r['name'].startswith('bridge'))
    assert all(r['sha256']==sha(r['file']) for r in words['checks'])
    assert all(r['sha256']==sha(r['file']) for r in exports.values())
    assert len({k['tag'] for k in cases})==36
    s=['<!-- SPDX-License-Identifier: Apache-2.0 -->','# V9-TITAN 119 | FeMoCo76o113e','',
       f"**KILL for the tested K ≤ 74 fits.** Best continuous e₂ {m['e2_mHa']:.12f} mHa, λ_eff {m['lambda_eff']:.12f}. The 16.5 mHa gate was missed by {m['e2_mHa']-16.5:.9f} mHa. No modular word locking was triggered.",
       '',f"The best state was `{best['tag']}`. The two relaxed errors were {best['relax_all_psd_mHa']:.9f} and {best['relax_rc_psd_mHa']:.9f} mHa. These refer only to the fitted projector span. They allow cross-sector coefficients unavailable in the grouped model.",
       '',f"The final fixed-penalty LM continuation accepted {tr0[-1]['lm']} of {tr0[-1]['attempts']} attempts. The final 48 changed e₂ by {gate['gain_last48_mHa']:.12g} mHa. The operational plateau test used a tolerance of 0.01 mHa improvement over 48 attempts above 17.5 mHa. At the damping cap, retries can repeat the same direction. This is a local stopping decision. Earlier longer L-BFGS runs were still improving. No global impossibility follows.",
       '', '## 11/127/37 fallback','',f"**Two strict passes on one seven-bit table. Sub-244M missed.** [balanced119](exports/balanced119.npz) is preferred at e₁ {lead['e1_mHa']:.12f} mHa, e₂ {lead['e2_mHa']:.12f} mHa and λ_eff {eff:.12f}. The alternative weights are in [safe0_1](exports/safe0_1.npz). Both preserve three m16 L12 transitions (B10, B12, B14) and four m20 transitions (B4, B5, B7, B8).",
       '',f"The best fit changed {diff[:76].sum()} one-body words and one two-body word in B0–B2 versus #100. B3–B14 are byte-identical. The handoff passed {evidence['handoff']['split_batch_address_checks']:,} address checks and {evidence['handoff']['parity_checks']:,} parity checks across both weight sets. All seven attempts to attach one more m20 transition missed the chemistry gate. B13 came closest on e₂ at 25.21245 mHa. Disjoint seven-L12 and chained eight-, nine- and ten-L12 trials met their structural checks but missed the error caps.",
       '',f"At Q=405 and T_nl=6,439, a pass must cost at most {pmax:,} CCX for a score under 244M. This gives {score(pmax):,.3f} versus {score(pmax+1):,.3f} for one more CCX. Reusing the historical 3,603 figure as a scenario gives {score(3603):,.3f}, {3603-pmax} CCX over budget. The changed words require a fresh compiler run. No physical cost, official circuit check or salt run is claimed for these exports.",
       '', '## Independent raw FCIDUMP replay of integer tables','',
       '| Candidate | e₁ (mHa) | e₂ (mHa) | Λ | E_gap (Ha) | λ_eff | L12 | m20 | Strict |','|---|---:|---:|---:|---:|---:|---|---|---|']
    for r in sorted(words['checks'],key=lambda x:(not x['strict_pass'],x['metrics']['lambda_eff'])):
        v=r['metrics']
        cols=' | '.join(f"{v[k]:.12f}" for k in ('e1_mHa','e2_mHa','Lambda','E_gap','lambda_eff'))
        term=','.join(str(a) for a in r.get('terminal',[])) or '–'
        reg=','.join(str(a) for a,z in enumerate(r['ranks']['M16']) if z==20) or '–'
        s.append(f"| {Path(r['file']).stem} | {cols} | {term} | {reg} | {'PASS' if r['strict_pass'] else 'FAIL'} |")
    s+=['','The strict gate requires e₁ and e₂ ≤19.96 mHa, λ_eff ≤46.945 and an in-domain gap. The numerical SHL input is the byte-identical copy in #102 of #98 joint0_1. The #100 control is the released submission. Trials include protected free-leader edits, joint offset and W refits, and disjoint or chained follower layouts. Rank alone does not determine the physical CCX cost.','']
    for name,r in exports.items():
        v=r['metrics']
        p=math.ceil((244000000/(405*v['lambda_eff'])-6439)/2)-1
        s+=[f"- [{name}](exports/{name}.npz) · SHA-256 `{r['sha256']}` · maximum {p} CCX/pass to beat 244M at Q=405 and T_nl=6439."]
        src=next(k for k in words['checks'] if Path(k['file']).stem=='import100')
        if src['words_sha256']==r['words_sha256'] and np.array_equal(np.load(src['file'])['tree_edges'],np.load(r['file'])['tree_edges']):
            s.append(f"  The unchanged #100 table would project to {405*v['lambda_eff']*(6439+2*3603):,.6f} using its historical 3,603 CCX/pass.")
    s+=['','## Continuous grid','',
        'Each row is the lowest e₂ checkpoint below λ_eff 47.0 within that cell. The independent CPU verifier reconstructed all two-body rows from B, α, π and the four exceptions. U₁ uses the 76 free one-body eigenvectors. The JSON files preserve unrounded values, every checkpoint digest and all cycle traces.','',
        '| Shape | K | Mode | Steps | e₁ (mHa) | e₂ (mHa) | Λ | E_gap (Ha) | λ_eff | All PSD | RC PSD |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in sorted(cases,key=lambda d:(label(d)[0],-int(label(d)[1][1:]),d['e2_mHa'])):
        r,k,mode=label(a)
        shape='15/95/29' if r=='15' else '24/63/24'
        v=rows[a['tag']]['metrics']
        s.append(f"| {shape} | {k[1:]} | [{mode}](checkpoints/{a['tag']}.npz) | {a['it']+a.get('prior_steps',0)} | {v['e1_mHa']:.4g} | {v['e2_mHa']:.9f} | {v['Lambda']:.9f} | {v['E_gap']:.12f} | {v['lambda_eff']:.9f} | {a['relax_all_psd_mHa']:.9f} | {a['relax_rc_psd_mHa']:.9f} |")
    s+=['','## Method and limits','',
        'A preliminary leader sweep caught an address-offset error when checking the sign carrier. The corrected sweep checks complete addresses before slicing away the 76 one-body rows. Rejected trials and solver stops are retained in results.json. The two-body fit uses an FP64 residual anchor, FP32 differentials, native CUDA Givens kernels and a preconditioned limited-memory inverse. Each W block enters through W Wᵀ. Conditional sweeps use Cholesky whitening followed by a truncated symmetric eigensolve. The inner λ penalty is smooth. Exact eigenvalues, copy rotations and a gap retraction to 3.914912 Ha control checkpoint selection. The strongest branch also used matrix-free shared-coordinate LM with the normal operator pulled back through the angular Jacobian. Steps count accepted updates on the saved lineage after import. A fixed budget was used for weaker cells. Their endpoints cannot establish asymptotic floors.',
        '', 'The affine model uses seven high-address bits with a donor gauge. Arbitrary high shifts use a zero donor reference. The selective variants rank mass times squared incoming amplitude among the first 40 edges. MSB shifts start on the 3- or 4-bit grid and undergo a one-tick neighbor screen with joint acceptance, with continuous base angles throughout. Only legal addresses were tested. The arbitrary π maps and high-address exceptions require a separate circuit design.',
        '',f"The CPU check recomputed the joint derivative of the unpenalized residual with relative difference {audit['gradient_check']['relative']:.4g}. Raw FCIDUMP SHA-256 `{raw['pins']['FCIDUMP']}`. See [continuous replay](replay_continuous.json), [word replay](replay_words.json), [full ledger](results.json), [handoff](loader_handoff.json) and [independent rank check](handoff_check.json).",
        '', '## Hardware and reproduction','',
        f"Windows peak working set {stats['peak_working_set_bytes']:,} bytes per process. CUDA allocator peaks {stats['torch_peak_allocated_bytes']:,} bytes allocated and {stats['torch_peak_reserved_bytes']:,} bytes reserved. Maximum sampled board use {stats['board_sample_max_MiB']} MiB including external usage. WDDM provides no exact per-process board high-water mark here. The first pilot had only point observations. Final board memory {stats['final_gpu_MiB']} MiB. Active external GPU processes at final readback numbered {len(stats['external_pids'])}.",
        '', 'The first GPU run saw only PID 58852 at 246 MiB. A session interruption stopped one optimization after 26 completed cells. On resume the device was empty. The external hoj.exe process reappeared with Python PID 38360. The admission guard was updated only after checking its ancestry and the restored 246 MiB baseline. By the last GPU launch the external process was gone again. No external process was touched. No WSL, upload, graph capture or online service was used.',
        '', 'Run from this directory in Windows PowerShell for numerical verification. Replaying a full ledger refreshes local reports. For trajectory regeneration use a fresh sibling copy with only source files and the same relative sibling inputs. Use stage1.ps1, then stage3.ps1 only if the stored plateau rule fires. These commands use the existing native virtual environment and one BLAS thread. Timing and CUDA reductions can vary. Exact comparisons start with the archived checksums.','',
        '~~~powershell','. .\\env.ps1',"$env:CUDA_VISIBLE_DEVICES='-1'",'& $py -B -u replay119.py continuous','& $py -B -u audit119.py','& $py -B -u collect119.py list','& $py -B -u replay119.py words','& $py -B -u collect119.py select','& $py -B -u report119.py','~~~']
    Path('RESULTS.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
    save('results.json',evidence)
    hashes={str(f):sha(f) for f in sorted(Path('.').rglob('*')) if f.is_file() and f.name!='SHA256SUMS.txt'}
    Path('SHA256SUMS.txt').write_text(''.join(f'{v}  {f}\n' for f,v in hashes.items()))
    print('ledger',sha('results.json'),'report',sha('RESULTS.md'),'passing',list(exports))
if __name__=='__main__':main()



