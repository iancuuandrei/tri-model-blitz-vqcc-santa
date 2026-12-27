# SPDX-License-Identifier: Apache-2.0
from decision63 import root,read,sha
import re,sys,json,statistics,csv
def main():
    report=read('decision63.json');chosen=report['selected'];opts=report['variants']
    cap={'src':'First','sparse':'Sparse','hoist':'Hoist','chart':'Chart','pencil':'Pencil'}
    name=cap[chosen]; v=opts[chosen];g=v['google'];n=v['native'];h=v['historical'];tag=v['resources']['sha256'][:16]
    base=read('control/Clean/receipts/d504269242bcf1ad/results.json')['official']
    score=g['mean_cost']/1e9;score0=base['mean_cost']/1e9
    delta_T=base['mean_T']-g['mean_T']
    tgap=g['mean_T']-(304332000000/(889**2*1.1912604648115832))
    loc=root/ chosen /'receipts'/tag
    info=read(loc/'official-0.json')
    assert all(read(loc/f'official-{i}.json')['workers']==2 for i in range(3))
    assert sha(root/'source.zip')==v['isolated_rebuild']['source_sha256']
    assert sha(root/'dqi.kmb')==v['resources']['sha256']
    def stats(log):
        return [int(i) for i in re.findall(r'Memory peak bytes (\d+)',log.read_text(encoding="utf-8-sig",errors='replace'))]
    off=max(k for log in (root/chosen/'receipts').glob('official-*.log')for k in stats(log))
    eng=max(k for folder in opts for log in (root/folder/'receipts').glob('engine-*.log')for k in stats(log))
    builds=max(k for log in [*root.glob('*iso*.log'),*(root/folder/'tmp/emit63.log'for folder in opts)]for k in stats(log))
    assert off<=3*2**30 and max(eng,builds)<=1536*2**20
    lines=[];out=lines.append
    out(f"# DQI 63 {name} · 889 qubits")
    out(f"**Google mean {score:.9f}B, {g['passes']}/3 draws passed, {g['value_errors']} value and {g['phase_errors']} phase errors in 307,200 shots.** The five native draws had {n['value_errors']} value error and {n['phase_errors']} phase errors in 512,000 shots. The five requested historical batches had {h['required_batch_errors']} errors in 1,280 shots, including zero failures on the five named lanes. The broader replay had {h['all_errors']} errors in {h['all_shots']:,} shots.")
    out(f"The measured improvement over the supplied #55-Clean Google mean of {score0:.9f}B is **{score0-score:.9f}B** or {delta_T:.6f} charged T per shot. The circuit remains {score-304.332:.9f}B above the supplied 304.332B public target. At the same width and zero-error repetition factor that target needs a further {tgap:,.3f} charged T per shot. The requested large S3 reduction was not achieved.")
    if not v['zero_native_and_five_historical_batches']:
        out("**The strict zero-error criterion was missed.** The official improvement qualifies by the score threshold. The one remaining native error was council5-55-D, batch 94, lane 19, weight 29. Its slot-5 extraction pivot was zero and its 12 by 11 polynomial matrix had rank 10. The five mandatory historical batches are clean. The public coordinate changes move the singular cases and cannot guarantee zero errors on new inputs.")
    else:
        out("The chosen binary meets the requested sampled zero-error criterion. A zero denominator remains possible on other inputs.")
    out('## Artifacts and independent reproduction')
    r=v['resources'];rr=v['isolated_rebuild']
    out(f"Retained dqi.kmb SHA-256 {r['sha256']}. The isolated clean extraction verified {v['archive_members']-1} input digests. Both the digest and a direct comparison of all {rr['compared_bytes']:,} bytes matched. Standalone Apache-2.0 source.zip SHA-256 {rr['source_sha256']}. The source includes inherited notices, manifest, compiler and verification harness. It contains no circuit or prebuilt executable. See its README.md for rebuild instructions and EVIDENCE.md in the evidence archive for independent diagnostics.")
    out(f"Q = 889, {r['num_bits']:,} classical bits, highest index {r['highest_index']:,}, 70 syndrome and 4,095 outcome registers of width 12, Z_POW = 0, {r['ops']:,} operations, reaction depth {info['reaction_depth']:,}, {r['raw_T']:,} raw T and {r['static_T']:,} lowered static T. Intermediate KMB files and rebuilt duplicates were removed. The root binary is the only retained circuit.")
    out("## Measurements and selection")
    table=["| Build | Native value / phase | Charged T, 5 draws | Score, 5 draws (B) | Score, first 3 native (B) | Requested batch errors | All replay errors / shots |","|---|---:|---:|---:|---:|---:|---:|"]
    for k,item in opts.items():
        ff=item['native'];bb=item['historical']
        table.append(f"| {cap[k]} | {ff['value_errors']} / {ff['phase_errors']} | {ff['mean_T']:,.6f} | {ff['mean_score']/1e9:.9f} | {item['shared_native_score']/1e9:.9f} | {bb['required_batch_errors']} | {bb['all_errors']} / {bb['all_shots']:,} |")
    out('\n'.join(table))
    out("All five candidates used the Full Chien controller and the fixed draws from #55. The choice used the first three native scores for the requested official threshold, required clean original batch replays and gave preference to zero errors over all five draws. Only the chosen build was tested with the local Google CLI. The official and native results on the same three salts agree on score, charged T, reaction depth, operation count, value and phase errors, qubit count and circuit identity. Those 307,200 shots are included in the 512,000. The separate historical tests are excluded from both means. Every binary hash changes the sampled inputs. The choice across candidates is not an independent estimate of a general failure rate.")
    table=["| Salt | Native value / phase | Mean T | Native score (B) | Official score (B) | Google seconds |","|---|---:|---:|---:|---:|---:|"]
    for i,a in enumerate(n['draws']):
        gi=read(loc/f'official-{i}.json') if i<3 else None
        tail=f"{gi['score']/1e9:.9f} | {gi['seconds']:.2f}" if gi else "— | —"
        table.append(f"| {a['salt']or'default'} | {a['value_errors']} / {a['phase_errors']} | {a['toffoli_count']:,.6f} | {a['score']/1e9:.9f} | {tail} |")
    out('\n'.join(table))
    lines_f=[]
    for f,item in opts.items():
        path=root/f/'receipts'/item['resources']['sha256'][:16]
        for j in range(5):
            q=read(path/f'engine-{j}.json')
            for bad in q.get('failed_batches',[]):
                lines_f.append(f"* {cap[f]} native {q['salt']or'default'}, batch {bad['index']}, value lanes {bad['value']}, phase lanes {bad['phase']}.")
        for bad in item['historical']['all_bad']:
            lines_f.append(f"* {cap[f]} historical {bad['salt'] or 'default'}, batch {bad['batch']}, value lanes {bad['value']}, phase lanes {bad['phase']}.")
    out("### Every observed failing batch on the five builds")
    out('\n'.join(lines_f))
    out("## Changes and stage costs")
    out("In the controlled replays both failure families satisfy the same condition. The current remainder vanishes modulo its active irreducible quadratic. The multiplication map then loses one rank. On three original inputs that condition makes an interior second head zero and the preceding synthesis closing reads 0/0. On two it makes converter division impossible. Changing the public extraction order alone restores three, changing converter places alone restores two, and changing both restores all five in the word model. The real full-batch replays are reported separately above. SINGULARITIES.md gives the proof, exact lines and all five witnesses. The changed order and irreducibles cost zero extra T and move the exceptional minors. They do not make all divisors nonzero.")
    out("Sparse, Hoist, Chart and Pencil use linear conjugation of the terminal padding addition, a controlled transfer on the regular even branch, a shortened padded-head return and a retained flag. The latter transfers use regular-trajectory zero identities. Hoist additionally stores the fourth interpolation value in place, retaining a lower polynomial evaluation through all 14 extraction updates. This saves 84 raw T and 82 lowered T relative to Sparse. Chart additionally uses direct basis transitions through the walk and into the interpolation pencil. It removes 2,823,184 raw converter operations (19.51%) with unchanged Toffoli count. Pencil also shares the left basis across both payloads and the product phase payments. Together these changes remove 3,670,748 raw converter operations (25.37%) at unchanged T. The source and receipts are preserved for every unselected build.")
    table=["| Stage | #55-Clean Google T | Selected Google T | Saving |","|---|---:|---:|---:|"]
    for key in ('extract','terminal','synthesis','converter','chien','converter_return','synthesis_return','terminal_return','extract_return','total'):
        a,b=base['stage_means'][key],g['stage_means'][key]
        table.append(f"| {key.replace('_',' ')} | {a:,.6f} | {b:,.6f} | {a-b:,.6f} |")
    out('\n'.join(table))
    out("Stage values use a replay of classical conditions with Chien calculated as the residual. Only total cost is directly reported by Google. ARCHITECTURE.md and the evidence contain the per-level walk ledger, two- and four-level block factorizations, virtual-denominator witnesses and finite product searches. No modeled savings appear in the official result.")
    out('## Run controls')
    out(f"CPU only. No GPU work, Kaggle upload or submission. The unmodified verify_submission_dqi.py CLI ran in WSL with --format kmb --max-workers 2 and the three fixed salts. Its SHA-256 is f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65. The unmodified kickmix.so was independently hash-checked. The baseline allocator shim uses unnamed file backing for large C++ allocations only. The Windows job cap was 1,450 MiB. Build and native WSL scopes were capped at 1,536 MiB each, at most two at once. The verifier had the WSL allowance of 3 GiB to itself. Reported maximum WSL peaks were {builds:,} bytes during emission or isolated builds, {eng:,} in the native scopes and {off:,} in the selected official scope. Both providers count phase errors on value-correct shots.")
    (root/'RESULTS.md').write_text('\n\n'.join(lines)+'\n',encoding="utf-8",newline='\n')
    print(name,score,delta_T,off)
if __name__=="__main__":main()
