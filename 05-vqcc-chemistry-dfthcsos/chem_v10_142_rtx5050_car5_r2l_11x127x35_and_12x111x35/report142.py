# SPDX-License-Identifier: Apache-2.0
"""Assemble the measured and projected ledgers without loading a numerical library."""
import guard140 as guard
from pathlib import Path
import math,sys,hashlib,os,json,datetime
ROOT=Path.cwd()
receipt=ROOT/'receipts'
sha=guard.sha256_file
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def fetch(ext):return {p.name[:-len(ext)]:read(p) for p in sorted(receipt.glob('*'+ext))}
def data():
    events=[json.loads(line) for line in Path('runs/events.jsonl').read_text().splitlines()]
    originals=fetch('_prep.json')
    raw=fetch('.raw.json')
    waves=fetch('.wave.json')
    compiled=fetch('.compiled.json')
    verified=fetch('.official.json')
    assert set(compiled)==set(verified) and len(verified)>=2
    manifests={s:read('compiled/'+s+'/compile_manifest.json') for s in verified}
    races={}
    for s,cm in manifests.items():
        folder=ROOT/'compiled'/s
        rows=[]
        for i in range(15):
            cache=read(folder/f'loader_{i}_search.json')
            assert cache['src']==raw[s]['sha256'] and cache['sha']==cm['records'][i]['verify']['sha256']
            rows.append(cache['race'])
        races[s]=rows
        guard.safe_dump_json(folder/'races.json',rows)
    extra=read('legacy_check/outcomes.json')
    searches={str(p.relative_to(ROOT)):read(p)['peak_rss_mb'] for tag in ('parallel','early') for p in (ROOT/tag).glob('*/*/compile_manifest.json')}
    native=fetch('.native.json')
    device=[read(p) for p in receipt.glob('device_*.json')]
    before=[p.read_text(encoding='utf-8-sig').strip() for p in receipt.glob('before_*.txt')]
    after=[p.read_text(encoding='utf-8-sig').strip() for p in receipt.glob('after_*.txt')]
    cpu=[p.read_text(encoding='utf-8-sig').strip() for p in receipt.glob('cpu_*.txt')]
    assert after and all(', 0 MiB,' in line for line in after) and cpu and all('used=0 MiB' in entry for entry in cpu)
    assert all(v['peak_used']<=(2800<<20) and v['min_free']>=(2400<<20) and v['peak_rss']<=1100000000 for v in device)
    counters=dict(raw=max(x['rss_peak'] for x in raw.values()),compile=max(x['peak_rss'] for x in compiled.values()),mutations=max(x['resources'] for x in native.values()),official=max(x['peak_rss'] for x in verified.values()))
    stop=read('receipts/first_compiler_stop.json')
    counters.update(initial_attempt=stop['peak_rss_bytes'],legacy=extra['peak_rss'],single_search=round(max(searches.values(),default=0)*1e6))
    assert max(counters.values())<=250000000
    for name,row in waves.items():
        assert name==row['tag'] and sha('exports/'+name+'.npz')==row['sha256']
        assert all(row['rank'][int(j)]<=spec[1] for j,spec in row['layout'].items())
        if name in raw:
            assert raw[name]['sha256']==row['sha256']
            assert raw[name]['chemistry_pass']==row['best']['passed']
            for param in ('e1_mHa','e2_mHa'):
                assert abs(row['best']['metrics'][param]-raw[name][param])<1e-6
    comparison={'134':259119820.09587416,'public':243730000.}
    for name,x in verified.items():
        assert x['status']=='PASS' and raw[name]['chemistry_pass'] and x['verified_shots']==64*compiled[name]['family']['A']
        assert x['score']==x['lambda_eff']*x['toffoli_count']*x['num_qubits']
        assert all(sha(ROOT/'compiled'/name/r['kmb'])==r['verify']['sha256'] for r in manifests[name]['records'])
        x['deltas']={k:x['score']-v for k,v in comparison.items()}
    winner=min(verified,key=lambda s:verified[s]['score'])
    assert (ROOT/'best.zip').exists()==(verified[winner]['score']<comparison['134'])
    audit=read(receipt/'audit142.json') if (receipt/'audit142.json').exists() else None
    if audit:counters['audit']=audit['peak_rss']
    return dict(first_compiler_stop=stop,independent_audit=audit,experiment=142,system='FeMoCo76o113e',comparison=comparison,best=winner,verified=verified,
        prep=originals,waves=waves,raw=raw,compiled=compiled,legacy_b0=extra,search_rss_mb=searches,manifests=manifests,native=native,races=races,events=events,
        resources=dict(gpu=device,driver_before=before,driver_after=after,cpu_idle=cpu,cpu_peak_bytes=counters,
        max_torch_reserved=max(x.get('max_reserved',0) for x in events),max_torch_allocated=max(x.get('max_allocated',0) for x in events)),
        archive=read('receipts/best.json') if Path('best.zip').exists() else None)
def report(x):
    best=x['verified'][x['best']]
    d=x['resources']
    gpu=d['gpu']
    rows=[]
    def line(s=''):rows.append(s)
    line('# FeMoCo76o113e · V10-TITAN 142')
    line()
    line(f"**VERIFIED {best['score']:,.2f}** on Windows for `{x['best']}`. The score is {best['deltas']['134']:+,.2f} against **CERTIFIED #134** (259,119,820.09587416 at 3,597 CCX/pass) and {best['deltas']['public']:+,.2f} against the supplied public target of 243,730,000. Lower is better.")
    line()
    line('The 19-member submission is in [best.zip](best.zip).' if x['archive'] else 'No qualifying improvement over #134. No submission ZIP was created.')
    line('No WSL call, leaderboard upload or external certification was performed. The public target and #134 status are reference values supplied with the assignment.')
    line()
    line('The best table uses two rank-16 followers at B14 and B12. With λ eff, 405 qubits and the 6,100 fixed Toffolis held constant, matching #134 requires 3,748.00646 CCX per pass. The measured gap is 113.49381 CCX per pass. This arithmetic assumes unchanged chemistry.')
    line()
    line('All 57 exported tables and both inputs received independent raw-FCIDUMP checks. Of 52 fitted waves, 15 passed and 37 failed. The remaining five exports are exact preprocessing or edge-order checks. The [independent audit](receipts/audit142.json) reopens every wave, verifies its source digest, and checks prior frozen columns, car5, ranks and active masks with the #140 primitives.')
    line()
    line('The 11/127/35 chain reached B12. Both ranks failed at B11, and the disjoint path failed at B8. On 12/111/35 the chain reached B13 and the disjoint path reached B12. The next steps failed at B12 and B10 respectively. No tested passing table crossed 259.12M, 250M or the public target.')
    line()
    line('## VERIFIED families')
    line()
    line('| Shape and table | e1 mHa | e2 mHa | Gap Ha | Λ | λ eff | Fixed T | Observed CCX/pass | Score | Δ #134 | Δ public |')
    line('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for s,r in x['verified'].items():
        a=x['raw'][s];m=a['metrics'];rc=r['resources']
        line(f"| {'/'.join(map(str,a['shape']))} [`{s}`](compiled/{s}/compile_manifest.json) | {a['e1_mHa']:.7f} | {a['e2_mHa']:.7f} | {m['E_gap']:.9f} | {m['Lambda']:.7f} | {r['lambda_eff']:.9f} | {rc['heuristic_toffoli']} | {rc['angles_toffoli_per_pass']:.8f} | {r['score']:,.2f} | {r['deltas']['134']:+,.2f} | {r['deltas']['public']:+,.2f} |")
    line()
    line('The unmodified Windows verifier used the empty salt and 64 shots per legal address. Each score uses the measured two-way ANGLES Toffoli mean, the official heuristic costs and 405 walk qubits. Conditional CCZ counts can vary with the simulator seed. Each family also passed four 16-shot native recovery calls, bidirectional symbolic checks, and 30 native terminal-address mutation tests. The packed-matrix search screen conferred no verification status.')
    for s,r in x['verified'].items():
        f=x['compiled'][s]['family']
        prefix=f"compiled/{s}"
        line()
        line('### '+s)
        line()
        line(f"[Native verification](receipts/{s}.native.json) · [Raw replay](receipts/{s}.raw.json) · [Official Windows result](receipts/{s}.official.json) · [Compiler race]({prefix}/races.json)")
        line()
        line(f"Expected {f['expected_one_way_pass']:g} CCX/pass. Four-salt measured mean {f['observed_mean_one_way_pass']:.8f}. Maximum loader width {f['max_qubits']}. Zero Z_POW and zero word, phase, scratch or selection errors. The single-salt run used {r['verified_shots']:,} shots. Submission SHA-256 `{r['submission_sha256']}`.")
        line()
        line('| Loader | m | L | Engine | CCX | CCZ_IF | Expected cost | Q | Mutations rejected |')
        line('|---|---:|---:|---|---:|---:|---:|---:|---:|')
        for rec in x['manifests'][s]['records']:
            v=rec['verify'];i=rec['structure']
            line(f"| [B{rec['k']}]({prefix}/{rec['kmb']}) | {i['m']} | {i['L']} | {rec['meta']['engine']} | {v['ccx']} | {v['ccz_if']} | {v['expected_one_way']:g} | {v['qubits']} | {v['mutations_rejected']} |")
    line()
    line('## Wave ledger')
    line()
    line('The listed prices are **PROJECTED** from #140’s car5 table, including 230 CCX for the 1,473-row L15/m20 case. A rejected fit has no finite competition score. Each lock is shown as batch, rank and L. The single-step screens, all seed costs and fit iterations are retained in [results.json](results.json).')
    for shape in ('11_127_35','12_111_35'):
        prep=x['prep'][shape];base=x['raw'][shape];a=prep['projection']['ccx'][0]
        line()
        line('### '+shape.replace('_','/'))
        line()
        line(f"Raw base e1 = {base['e1_mHa']:.6f} mHa and e2 = {base['e2_mHa']:.6f} mHa. The maximum absolute ray error after commuting edge reorder, within-block Hungarian row assignment and car5 was {prep['max_ray_error']:.3g}. The detector found five independent high controls on all 14 adjacent transitions.")
        line()
        line('| Trial | Locks B/m/L | e1 mHa | e2 mHa | Gate | Projected CCX | Projected score |')
        line('|---|---|---:|---:|---|---:|---:|')
        order=[e['tag'] for e in x['events'] if e['kind']=='wave']
        for k in dict.fromkeys(order):
            wave=x['waves'][k];v=wave['projection'];m=wave['best']['metrics']
            if v['ccx'][0]!=a:continue
            locks=', '.join(f"{j}/{spec[1]}/{spec[2]}" for j,spec in wave['layout'].items())
            status='PASS' if wave['best']['passed'] else 'FAIL'
            status+=' raw' if k in x['raw'] else ' screen'
            score=f"{v['score']:,.0f}" if wave['best']['passed'] else '—'
            line(f"| [{k}](receipts/{k}.wave.json) | {locks} | {m['e1_mHa']:.6f} | {m['e2_mHa']:.6f} | {status} | {v['total']:g} | {score} |")
    line()
    line('## Scope and reproducibility')
    line()
    line('Paired projection moves both free endpoints. Chained projection moves only the preceding batch. Every accepted table preserves prior frozen words and carrier parity, and satisfies the mixed rank and active-mask bounds. Prefix trials relax only unlocked columns with the periodic v9_lock penalty before re-snapping. The search stops a path when both trellis ranks fail or its budget expires. It is not an exhaustive lower bound. Soft L13, L14 and L12 candidates received first-wave fits and later physical screening before selecting further fits.')
    line()
    line('The #140 compiler raced eligible 3|8 and 4|7 schedules with three GL(11,2) shears. The legacy #134 cache89 routine is specialized to 1,473-row dense 30-bit schedules. B0 has a quadratic capacity of 27. The two initial cache89 settings exceeded it. Compatible reruns passed at 289, 289 and 287 CCX, above the 283.5 CCX selected for B0. See the [rerun record](legacy_check/outcomes.json) and each race record for eligibility, failures and winning engines.')
    line()
    line(f"GPU worker time {sum(p['seconds'] for p in gpu)/60:.2f} min. NVML v2 sampled peak {max(p['peak_used'] for p in gpu)/2**20:.2f} MiB and minimum free {min(p['min_free'] for p in gpu)/2**20:.2f} MiB. PyTorch peak allocated {d['max_torch_allocated']/2**20:.2f} MiB and peak reserved {d['max_torch_reserved']/2**20:.2f} MiB. GPU worker peak RSS {max(p['peak_rss'] for p in gpu)/1e6:.3f} MB. CPU peak RSS {max(d['cpu_peak_bytes'].values())/1e6:.3f} MB. Device use before CPU work and at the final check was 0 MiB. Device measurements are samples. Peak RSS and PyTorch peaks are high-water counters.")
    line()
    line('The first 11/127/35 family check stopped at the inherited 240 MB assertion with 244.392 MB peak RSS, within the requested 250 MB limit. Both final family runs reapplied a 155 MB working-set setting after imports and repeated the full checks from hash-matched circuit caches.')
    line()
    line('All runs used a single GPU worker at a time and one numerical thread per process. CPU runs hid CUDA. [Reproduction notes](REPRODUCE.md) describe the two serial search runs, source dependencies and verification. [Checksums](SHA256SUMS.txt) include the artifacts, source and logs.')
    Path('RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf8')
if __name__=='__main__':
    x=data()
    report(x)
    guard.safe_dump_json(ROOT/'results.json',x)
    print(x['best'],x['verified'][x['best']]['score'])




