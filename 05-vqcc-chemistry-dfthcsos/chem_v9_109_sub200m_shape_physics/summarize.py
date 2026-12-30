# SPDX-License-Identifier: Apache-2.0
"""Assemble the numerical ledger and tables without rerunning optimizations."""
from runtime109 import *
from sub200_atlas import row
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def name(z):return '/'.join(map(str,z))
def load(folder): return {f.stem:read(f) for f in sorted(Path(folder).glob('*.json'))}
def summary():
    cat=read('catalogue.json')
    atlas=read('atlas.json')
    spec=read('spectrum.json')
    diag=read('diagnostics.json')
    seeds=read('seeds_sub200/replay.json')
    fresh=load('fresh')
    hybrid=load('hybrid')
    tuned=load('tuned')
    assert len(fresh)==len(hybrid)==10 and len(tuned)>=10
    for z in seeds:assert z['sha256']==sha(z['file'])
    assert len(seeds) in (3,4)
    for z in diag:
        assert z['rank']<=z['all_projectors']+1e-5<=z['all_copies']+1e-5<=z['origin']['e_c_mHa']+1e-5
    lines=[]
    add=lines.append
    def table(headers,vals):
        add('| '+' | '.join(headers)+' |')
        add('|'+'|'.join(['---']*len(headers))+'|')
        for v in vals:add('| '+' | '.join(map(str,v))+' |')
        add('')
    add('## Seed readback\n')
    add('Every row uses its measured normalization and J = 5. The final two integers are CCX per pass. The score columns are conditional on retaining the continuous normalization through angle locking.\n')
    table(['R/B/C','e₂ mHa','λ_eff','Λ','gap Ha','M @3217','<200M','<215M'],
          [[f"[{name(z['shape'])}]({z['file'].replace(chr(92),'/')})",f"{v['e_c_mHa']:.9f}",f"{v['lambda_eff']:.9f}",f"{v['Lambda']:.8f}",f"{v['E_gap']:.9f}",f"{q['M3217']:.4f}",q['ccx200'],q['ccx215']]
           for z in seeds for v in [z['replay']] for q in [z['resources'][4]]])
    add('The scripts save U[R,B,76], W[R,B,C], H2_I[R,C], H1_I and Hsym_lower in float64. No loaded angle words or quantized one-body rows are implicit. Use U and W for joint training, retain H2_I for reproduction and recompute offsets after training. The seed ledger includes hashes, the mixed-sign cost trace, reconstruction checks and ceilings for all six J values.\n')
    measured={}
    for key,z in tuned.items():
        metrics=next((x['replay'] for x in seeds if x['shape']==z['shape']),z['corrected'])
        measured[key]=dict(metrics=metrics,resources=[row(*z['shape'],j,metrics['lambda_eff']) for j in range(1,7)])
    add('### Which measured fits could reach 200M or 215M?\n')
    add('At 3,217 CCX per traversal, 24/63/20 at J = 2 projects to 199.568049M and 26/63/20 at J = 1 to 199.231987M. Their respective budgets are only 3,229 across 38 batches and 3,239 across 75 batches. No implementation was timed at these J values. At J = 5, 24/63/20 has the more forgiving cost target for 215M, while 26/63/20 has more error margin. This table uses the measured post-rotation λ_eff for the exported seed.\n')
    table(['R/B/C','J','K','Q','<200M','<215M','M @3217'],[[key.replace('_','/'),q['J'],q['K'],q['Q'],q['ccx200'],q['ccx215'],f"{q['M3217']:.6f}"] for key in ['24_63_20','26_63_20'] for q in measured[key]['resources']])
    add('## Cost scenarios\n')
    add('The first limits use λ_eff = 47 and J = 5. Paired columns are strict <200M / <215M CCX ceilings. The λ_eff = 46.86 scenario explains the approximate scores in the brief. The last column is the largest integer overhead J = 4 can carry while strictly beating J = 5 at 3,217 CCX.\n')
    def pair(z):return str(z['ccx200'])+' / '+str(z['ccx215'])
    table(['R/B/C','A','T_nl','Q','J5 @47','J5 @46.86','J4 @47','J3 @47','Δ4'],
          [[name((v['R'],v['B'],v['C'])),v['A'],v['T_nl'],v['Q'],pair(v),pair(z['at_4686']),pair(z['J'][3]),pair(z['J'][2]),z['J'][3]['extraCCX_vs_J5_3217']]
           for z in cat['selected'].values() for v in [z['main']]])
    add('### Maximum RC inside the specified B = 47 rectangle\n')
    add('All ties are retained. The same p is held across J only for this sensitivity calculation. A larger RC does not imply a smaller realized error.\n')
    table(['J','p','goal M','count of 165','max RC','R/B/C at max RC'],
          [[z['j'],z['p'],z['goal'],z['count'],z['max_rank'],', '.join(name([v['R'],47,v['C']]) for v in z['best']) or 'none'] for z in cat['frontier'] if z['p'] in (3205,3217) and z['goal']!=205])
    add('### Full grid counts at p = 3,217 and λ_eff = 47\n')
    add('These counts apply the necessary rank cutoff R min(B,C) ≥ 290. They omit all accuracy, angle and circuit feasibility checks.\n')
    table(['J','K','<200M','<205M','<215M'],[[j,74//j+1,*[atlas['counts'][f'J{j}_{target}'][4] for target in [200,205,215]]] for j in range(1,7)])
    add(f"The archive holds {atlas['triples_union']:,} distinct R,B,C triples. Among them {cat['window_count']:,} satisfy A in 1,501…1,840 and the necessary rank cutoff. Every one saves exactly seven Q at J = 4. The allowed added CCX ranges from {cat['extra_p4_range'][0]} to {cat['extra_p4_range'][1]} for this full envelope at p5 = 3,217.\n")
    add('## What the spectral floor misses\n')
    add('Errors in mHa. Each successive column restricts the allowed span further. The global and dictionary columns permit arbitrary cross-group mixing. The third column after the shape fixes the current copy span but still allows arbitrary PSD mixing. The last column is a direct replay of the archived fit using the packed metric.\n')
    table(['R/B/C','global PSD','all projectors','copy span','actual','parameters¹'],[[name(z['shape']),f"{z['rank']:.6f}",f"{z['all_projectors']:.6f}",f"{z['all_copies']:.6f}",f"{z['origin']['e_c_mHa']:.6f}",z['parameters']] for z in diag])
    add('¹ Generic local dimension count R[75B + BC − C(C−1)/2] after copy rotations. Symmetries, degeneracy and the chemical constraints can reduce the effective dimension.\n')
    add('## Fresh starts\n')
    add('The first two columns are the two-sided factor loss Σ λₖ ‖Vₖ − Π_g Vₖ Π_g‖² before diagonal dictionary extraction. The remaining columns are full residuals in mHa. Both spectral and pivot runs receive identical clustering, dictionary extraction, block sweeps and two orbital updates. B = 95 can span all 76 orbitals, but its rank-one dictionary remains restricted.\n')
    table(['R/B/C','cyclic','clustered','first PSD fit','spectral moved','pivot moved'],
        [[name(z['shape']),f"{s['baseline_two_sided']:.5f}",f"{s['two_sided']:.5f}",f"{s['uniform'][-1]:.3f}",f"{s['final']:.3f}",f"{z['pivot']['final']:.3f}"] for z in fresh.values() for s in [z['spectral']]])
    add('## Transferred starts and joint fits\n')
    add('Values in mHa. The first three numeric columns show the rank-only lower bound, direct copy truncation and 14 fixed-frame sweeps. The joint runs use the initialization described in the methods. Raw residuals precede gap rescaling. The last two columns reflect the corrected joint fit before final seed gauge optimization.\n')
    best={}
    rows=[]
    for key,h in hybrid.items():
        z=tuned.get(key,h)
        raw=z['optimization']['trace'][-1] if key in tuned else h['uniform'][-1]
        rows.append([name(h['shape']),f"{h['rank_lower_mHa']:.4f}",f"{h['uniform'][0]:.3f}",f"{h['uniform'][-1]:.3f}",f"{raw:.4f}",f"{z['corrected']['e_c_mHa']:.6f}",f"{z['corrected']['lambda_eff']:.6f}"])
        best[key]=dict(raw_upper_mHa=raw,rank_lower_mHa=h['rank_lower_mHa'],corrected=z['corrected'])
    table(['R/B/C','lower','truncated','fixed','raw','corrected','λ_eff'],rows)
    add('### Fixed effective copy budget\n')
    add('Six conditional PSD sweeps per allocation, same input frame and R(C−2) columns in total. The full column uses all RC columns and 14 sweeps, so only the first three columns isolate allocation. Zero-copy blocks are allowed in the adaptive test.\n')
    table(['R/B/C','uniform C−2','heavy five','singular values','full'],
        [[name(z['shape']),*[f"{z['rank_tests'][k]['history'][-1]:.4f}" for k in ['flat','heavy','adaptive']],f"{z['uniform'][-1]:.4f}"] for z in hybrid.values()])
    add('### Residual eigenblocks\n')
    add('The second column measures the compressed source before adding extra groups. The third includes residual Ritz clustering and 14 additional conditional sweeps. Improvements include added rank and solver iterations. They are not a controlled estimate of the benefit of clustering alone.\n')
    table(['R/B/C','before','after','joint raw','corrected'],
        [[name(z['shape']),f"{z['first'][-1]:.4f}",f"{z['enriched'][-1]:.4f}",f"{z['optimization']['trace'][-1]:.4f}",f"{z['corrected']['e_c_mHa']:.4f}"] for z in tuned.values() if 'enriched' in z])
    peak_rss=max(z['peak_RSS'] for z in [cat,atlas,spec,*diag,*seeds,*fresh.values(),*hybrid.values(),*tuned.values()])
    peak_rss=max(peak_rss,peak())
    add(f'Peak observed Windows working set across numerical stages was {peak_rss:,} bytes ({peak_rss/1e6:.3f} MB). The hard maximum was set to {cap:,} bytes per numerical process. Jobs ran serially.\n')
    add('## Seed SHA-256\n')
    for s in seeds:add(f"- {name(s['shape'])}  {s['sha256']}")
    out=dict(license='Apache-2.0',peak_RSS_bytes=peak_rss,scope='Continuous packed CPU and resource projections only',seeds=seeds,bounds=best,
             spectrum=spec,atlas=atlas,catalogue=cat,diagnostics=diag,fresh=fresh,hybrid=hybrid,tuned=tuned,measured=measured,
             solver_hashes={p.name:sha(p) for p in ROOT.glob('*.py')})
    save('results.json',out)
    Path('REPORT.md').write_text(Path('discussion.md').read_text(encoding='utf8')+'\n\n'+'\n'.join(lines)+'\n',encoding='utf8')
    print(peak_rss,sha('results.json'))
if __name__=='__main__':summary()
