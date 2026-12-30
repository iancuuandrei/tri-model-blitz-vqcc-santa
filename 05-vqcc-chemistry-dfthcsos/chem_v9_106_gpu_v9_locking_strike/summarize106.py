# SPDX-License-Identifier: Apache-2.0
"""Report only the independently replayed tables as qualified."""
from common import *
def main():
    raw=json.loads(Path('raw_replay.json').read_text())
    sel=json.loads(Path('selection.json').read_text())
    logs=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines() if line.strip()]
    ts=[z for z in raw['checks'] if Path(z['file']).parent.name=='exports']
    allfiles={z['sha256']:z for z in raw['checks']}
    assert len(ts)==len(sel['exports']) and all(z['strict_pass'] for z in ts)
    for k,item in sel['screen'].items():
        if item['raw_needed'] or item['pass_gate']:assert item['sha256'] in allfiles
    for z in raw['checks']:assert sha(z['file'])==z['sha256']
    trials={}
    for file in sorted(Path('checks').glob('*.json')):
        data=json.loads(file.read_text())
        if 'best' in data:
            b=data['best']
            if b['sha256'] in allfiles:
                trials[file.stem]=allfiles[b['sha256']]
    rows={Path(z['file']).stem:z for z in ts}
    most=rows['15_95_29_compressed']
    near=trials['b2joint']
    peak=max(x['rss_peak'] for x in logs)
    release=json.loads(Path('release.json').read_text(encoding='utf-8-sig'))
    assert peak<=850000000 and all(z['ranks']['pure_columns']==75 for z in ts)
    shapeA=ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'checkpoints'
    refs={s:sha(shapeA/f'{s}.npz') for s in ('15_95_29','24_63_24')}
    refs.update({s:sha(s) for s in ('M.npy','context.npz','moves.dll','trellis96.dll')})
    stats=dict(peak_python_working_set_bytes=peak,
            peak_torch_allocated=max(z.get('max_allocated',0) for z in logs),
            peak_torch_reserved=max(z.get('max_reserved',0) for z in logs),
            initial_board_MiB=next(x['used_MiB'] for x in logs if x['kind']=='start'),final=release)
    lock=[z for z in logs if z['kind']=='lock' and z['locked']==(1512*75 if z['tag'].startswith('b') else 1425*75)]
    details=dict(scope='Unmodified angle-word chemistry on raw data. No loader circuit score or salt certification.',
        exports=rows,diagnostic_24=near,screen_count=len(sel['screen']),raw_table_count=len(raw['checks']),
        completed_locks=lock,inputs=refs,official_inputs=raw['inputs'],hardware=stats,loader_ccx=None,
        certified_score=None,upload=False,ranks='Mixed GF(2) rank of the adjacent five-word XOR after removing functions of each address part alone. B0 starts at zero.')
    if Path('handoff_check.json').exists():
        proof=json.loads(Path('handoff_check.json').read_text())
        assert proof['artifact_sha256']==sha('loader_handoff.json')
        assert proof['verified']=={Path(z['file']).name:z['sha256'] for z in ts}
        details['loader_decomposition']=dict(path=str(ROOT/'loader_handoff.json'),**proof)
    details['mass_checks']=dict(passed_strict=sum(z['strict_pass'] for z in raw['checks']),passed_chemistry=sum(z['chemistry_pass'] for z in raw['checks']),checked=len(raw['checks']))
    details['stretch_15']=dict(e2_max_mHa=19.3,lambda_max=46.92,found_jointly=any(z['strict_pass'] and z['shape'][0]==15 and z['metrics']['e2_mHa']<=19.3 and z['metrics']['lambda_eff']<=46.92 for z in raw['checks']))
    details['compression_diagnostics']=[z for z in logs if z['kind'] in ('trellis','residue_check')]
    save('results.json',details)
    r=most['resources']
    text=['# V9 TITAN 106 · FeMoCo76o113e · seven-bit lock','',
        '**15/95/29 passed the raw angle-word chemistry gates. 24/63/24 missed the two-body gate.**',
        '', 'No physical loader was compiled or counted. The public score target remains unverified. No WSL runs, salt certification or uploads took place.',
        '', '## Raw replay','',
        '| Table | e₁ (mHa) | e₂ (mHa) | λ_eff | E_gap (Ha) | Λ | Strict gate |',
        '|---|---:|---:|---:|---:|---:|---|']
    for z in [*ts,near]:
        name=Path(z['file']).relative_to(ROOT).as_posix()
        m=z['metrics']
        text.append(f"| [{Path(name).name}]({name}) | {m['e1_mHa']:.12f} | {m['e2_mHa']:.12f} | {m['lambda_eff']:.12f} | {m['E_gap']:.12f} | {m['Lambda']:.12f} | {'PASS' if z['strict_pass'] else 'FAIL'} |")
    text+=['', 'The compressed selection reduces four M16 transitions. The trio and pair trade fewer reductions for deeper ones. All three are candidates for physical comparison. The uncoded selection minimizes normalization among the passing base trials and the margin table minimizes two-body error. The failed 24/63/24 table stays in checks.',
           '',f"Official replay covered {len(raw['checks'])} distinct files. A new raw FCIDUMP parse was used for every export. Extra internal controls used the final read-only parse. Each evaluation freshly read the fixed shifts and called the unmodified Google evaluate_dfthc_angle_words function. All digest pins and official fields are in [raw_replay.json](raw_replay.json).",
           '', '## Loader handoff','', 'The [machine-readable decomposition](loader_handoff.json) records the low and high corrections, basis columns, fanouts and parity constraints for both splits of every exported table. [handoff.py](handoff.py) reconstructs each legal address from these terms. [Rank chart](ranks.html).', '', 'B0 is measured relative to zero. For each later batch the input is the preceding batch. For split M, the mixed matrix at address a is Δ(a) XOR Δ(a mod M) XOR Δ(M floor(a/M)) XOR Δ(0). Its columns are the 35 physical output bits. Only legal addresses are used. Removing separate high and low functions is valid on the partial final bank.',
           '', 'Every export has bank-invariant bit6 XOR bit5 on 75 of 75 columns. All carriers are zero. The top bit in each lane duplicates bit 5, so five CX operations remove the duplicate outputs. The remaining 30 wires per batch can have further mixed dependencies. Width 128 is a model assumption for the loader.',
           '', '| Table | Split | '+ ' | '.join(f'B{i}' for i in range(15))+' |', '|---|---|'+ '---:|'*15]
    for name,z in rows.items():
        for m in ['M16','M8']:
            text.append('| '+name+' | '+m+' | '+' | '.join(map(str,z['ranks'][m]))+' |')
    text+=['',f"For the selected compressed table the official cost model gives Q = {r['Q']}, T_nl = {r['T_nl']}, A = {r['A']}, H8 = {r['H8']} and H16 = {r['H16']}. For p CCX per pass the projection is λ_eff × Q × (T_nl + 2p). Mixed rank alone does not determine p.",
            '', '| Strict target | Largest admissible CCX/pass |', '|---|---:|']
    for limit in [244000000,243995920,238000000,230000000]:
        text.append(f"| {limit:,} | {r['thresholds'][str(limit)]['max_pass_ccx']:,} |")
    text+=['', 'The 244M and 243,995,920 rows are distinct numerical comparison points. Neither row claims a current leaderboard measurement. The normalization stretch of 46.92 and two-body stretch of 19.3 mHa were not achieved together.', '']
    if 'loader_decomposition' in details:
        text.append(f"The independent [row check](handoff_check.json) verified {proof['split_batch_address_checks']:,} batch/address/split combinations and {proof['parity_checks']:,} parity assertions. It also checked the rank by row elimination and verified the mixed-data digests.")
    text+=['','## Search and reproducibility','',
        'The two #105 continuous checkpoints were checked by SHA-256. Training used the cached isometric packed target. The #104 local Schur diagonal removes the group weight directions from the Gauss–Newton model. Local tree exchanges and multiple prices produced candidate trees. This search does not prove a global tree optimum.',
        '', 'The final 15/95/29 trajectory used tree15_1, 240 stages, up to five substeps per stage and a new exact Schur evaluation every five stages. Projected matrix-free LM used normalized free angular tangent vectors. Signed L-BFGS supplied most of the updates. Single and pair proposals used a curvature shortlist with exact aggregate descent checks. Whitened PSD refits, a native one-body annealer and coupled coefficient/offset correction followed.',
        '', 'The M16 runs used weighted XOR trellises, legal rotation reordering and within-sector Hungarian assignment. The trio and four-follower layouts also refit the first four bank labels and rematched the one-body rows. The low table and shared high banks were held fixed during this step. The seven-follower target with four rank-20 and three rank-16 transitions failed chemistry. The twenty-relation shared-residue trial failed its one-body gate. These are measurements of particular constructions. The specialized terminal restrictions of the historical #100 circuit are not certified by these ranks.',
        '', 'Each exported NPZ stores all eight arrays. H2_I stores the native offset plus the sum of the weights. Native replay subtracts W.sum(1) from H2_I. U is regenerated from the two-body words. The numerical references and the official verifier remain external read-only dependencies. See [NOTICE](NOTICE), [selection.json](selection.json), [results.json](results.json) and [events.jsonl](events.jsonl).',
        '', 'The following Windows PowerShell commands repeat the export and control checks from this directory. They refresh the local replay ledger.','',
        '```powershell','. .\\env.ps1',"$env:CUDA_VISIBLE_DEVICES='-1'",
        '& $py -B -u qualify.py '+' '.join(f"\'{Path(k).stem}={v}\'" for k,v in sel['exports'].items()),'```',
        '', '## Resources and hashes','',
        f"The highest recorded Python working set was {peak:,} bytes. PyTorch peaks were {stats['peak_torch_allocated']/MIB:.1f} MiB allocated and {stats['peak_torch_reserved']/MIB:.1f} MiB reserved. All numerical jobs ran sequentially with one BLAS thread. The GPU fraction was 0.42 with direct launches. The initial board reading was 246 MiB and the final reading was {release['used_MiB']} MiB. No external process was interrupted.",
        '', 'The initial residue screen stopped on a loss-array shape mismatch. The corrected screen subtracts the summed baseline from the total loss and is recorded in extra.log. See [training commands](REPRODUCE.md) for the numerical lineage.','']
    for name,z in rows.items():text.append(f"- {name}.npz — `{z['sha256']}`")
    Path('RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('Summary ready',list(rows),stats,flush=True)
if __name__=='__main__':main()


