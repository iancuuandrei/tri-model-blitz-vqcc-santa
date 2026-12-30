# SPDX-License-Identifier: Apache-2.0
"""Generate the local certification report only from completed, validated runs."""
from pathlib import Path
from decimal import Decimal
import sys,json,re,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate134 import read,verify,sha,root,log
def report():
    verify()
    u=read('summary')
    a=read('independent_zip_audit')
    b=read('build')
    c=read('clean_rebuild')
    pre=read('preflight')
    p=pre['checked']
    line=read('lineage')
    assert line['preflight_sha256']==sha(log/'preflight.json') and line['schedules_sha256']==sha(Path('src/schedules.json'))
    score=Decimal(str(u['score']))
    gap=Decimal(u['score_savings_vs_100'])
    rounded=Decimal(str(pre['baseline100'])).quantize(Decimal('.01'))-score.quantize(Decimal('.01'))
    metrics=u['metrics']
    one,two=[Decimal(str(metrics[x]))*1000 for x in ('error_1','error_2')]
    peak=u['peak_rss_kib']
    s=['# Astra 134 · FeMoCo76o113e DF-THC-SOS','',
       f"**CERTIFIED · 3/3 PASS at {score:,.2f}** using the unmodified Google verifier locally in Ubuntu WSL. All three salts returned **{score:,}** with **3,597 CCX/pass**, **405 qubits** and **13,633 Toffolis per walk**. No upload or leaderboard run took place.",'',
       f"The full-precision reduction from #100 ({pre['baseline100']:,}) is **{gap:,}** points, or **{gap:,.2f}** rounded once. Subtracting the two displayed scores gives {rounded:,.2f}.",'',
       '[Submission](release/best.zip) · [Apache-2.0 source](source.zip) · [Reproduction](REPRODUCE.md) · [Summary](verify_logs/summary.json) · [Checksums](SHA256SUMS.txt)','',
       '## CERTIFIED · Official runs','',
       '| Salt | Result | Exit | Shots | Errors | Exact score | Peak KiB | Peak MiB | Elapsed |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in u['runs']:
        t=r['tag']
        name=json.dumps(r['salt'])
        elapsed=next(x for x in (log/(t+'.time.txt')).read_text().splitlines() if 'Elapsed (wall clock)' in x).split('): ')[-1]
        s.append(f"| `{name}` | [PASS](verify_logs/{t}.json) | {r['exit_code']} | {r['verified_shots']:,} | [{r['reported_errors']}](verify_logs/{t}.stderr.txt) | {r['score']:,} | [{r['rss_kib']:,}](verify_logs/{t}.time.txt) | {r['rss_mib']:.6f} | {elapsed} |")
    s+=['',f"**{u['verified_shots']:,} verified shots** across three distinct derived seeds, 64 shots per address per run. Each process exited successfully with empty stderr. Scores and costs had zero standard deviation. The three stdout files were byte-identical.",'',
        f"GNU time measured a maximum of **{peak:,} KiB ({peak/1024:.6f} MiB)**, leaving {983040-peak:,} KiB below 960 MiB. The [serial log](verify_logs/serial.tsv) and [environment](verify_logs/affinity.txt) record CPU affinity, single-thread numerical libraries and the private 912 MiB cgroup memory ceiling. All 29 [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) hashes match.",'',
        f"**Chemistry** used #129 `lower.npz` unchanged. The one-body error was {one.normalize()} mHa and the two-body error was {two.normalize()} mHa, leaving {(Decimal(20)-two).normalize()} mHa on the tighter bound. The fallback was unused. The gap was {metrics['E_gap']} Ha, Λ was {metrics['Lambda']} and effective λ was {metrics['lambda_eff']}.",'',
        'The walk costs 335 + 4,154 + 1,950 + 2 × 3,597 = 13,633 Toffolis. The 118 persistent and 287 temporary qubits total 405. The score equals effective λ × 13,633 × 405.','',
        '## VERIFIED · Windows CPU and reproducibility','',
        '- The [independent ZIP audit](verify_logs/independent_zip_audit.json) proved both directions on all 1,473 legal addresses from clean scratch for each of 15 loaders. All 44,190 directed transitions passed with zero selection, word, phase or scratch errors across every measurement outcome. The involution claim covers these reachable boundary states.',
        '- All 315 symbolic mutations and 30 additional symbolic point faults were rejected. [Native Kickmix tests](verify_logs/native_faults.json) separately rejected 30 faults confined to address 1,472, one phase and one selection fault per loader.',
        '- The [isolated rebuild](verify_logs/clean_rebuild.json) extracted only the 33 source members into a fresh directory, rebuilt the native libraries and regenerated every KMB. Direct comparison matched **19/19 members**, the full submission ZIP and the source archive. All eight NPY streams, the whole NPZ and the standalone tree matched the input. The supplied numerical fit is the starting point.',
        '- [Provenance](verify_logs/lineage.json) records the reconstruction of #131’s B0 schedule from the winning witness. The source stores search offsets and four quadratic directions. It synthesizes the gates without prebuilt circuits. B0 uses strict XOR, four initial stalls and zero terminal bridges. #125’s GL(11,2) maps use only X and CX around B10, B12 and B14. #100 supplies the remaining eleven schedules.','',
        '## VERIFIED · Loader costs and SHA-256','',
        'All loaders use 128 qubits, zero Z_POW and zero conditional CCZ. The [build log](verify_logs/build.json) records the component counts and [preflight](verify_logs/preflight.json) pins each original KMB.','',
        '| Batch | Low | High | Writes | CCX | HMR | Gates | KMB SHA-256 |','|---|---:|---:|---:|---:|---:|---:|---|']
    rows=b['loaders']
    for r in rows:
        s.append(f"| B{r['k']} | {r['low']} | {r['high']} | {r['writes']} | {r['ccx']} | {r['hmr']} | {r['ops']:,} | `{r['sha256']}` |")
    totals=[sum(r[key] for r in rows) for key in ('low','high','writes','ccx','hmr','ops')]
    assert sum(totals[:3])==totals[3]==3597 and totals[-1]==796642
    s+=['| **Pass** | '+' | '.join(f'**{v:,}**' for v in totals)+' | |','','## VERIFIED · Package and input SHA-256','',
        'The [manifest](SHA256SUMS.txt) covers every local file except itself. The [preflight receipt](verify_logs/preflight.json) includes the upstream compiler hashes.','',
        '~~~text']
    pairs={'release/best.zip':u['best_zip_sha256'],'source.zip':u['source_zip_sha256'],'Google submission identity':u['submission_sha256'],
           'lower.npz = submission.npz':u['input_sha256'],'fixed2.npz (unused)':p['#129/exports/fixed2.npz'],
           'angle_words (raw uint8)':u['angle_word_sha256']}
    pairs.update({k:v for k,v in a['member_sha256'].items() if k in ('LICENSE','NOTICE','tree_edges.npy')})
    pairs.update({'submission.npz/'+k:v for k,v in a['npy_payload_sha256'].items()})
    pairs.update({k:v for k,v in p.items() if k.startswith('dfthcsos/') or k=='Kickmix/Windows'})
    pairs['Kickmix/WSL']=next(x.split()[-1] for x in (log/'affinity.txt').read_text().splitlines() if x.startswith('kickmix '))
    s+=[f"{v}  {k}" for k,v in pairs.items()]+['~~~','']
    Path('RESULTS.md').write_text('\n'.join(s),'utf8',newline='\n')
    files=sorted(p for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS.txt')
    sums=''.join(sha(p)+'  '+p.relative_to(root).as_posix()+'\n' for p in files)
    Path('SHA256SUMS.txt').write_text(sums,'utf8',newline='\n')
    print(len(files),'hashes',u['score'],peak,u['best_zip_sha256'],u['source_zip_sha256'])
if __name__=='__main__':report()

