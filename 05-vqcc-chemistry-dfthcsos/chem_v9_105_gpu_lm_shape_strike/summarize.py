# SPDX-License-Identifier: Apache-2.0
"""Package primary and exploratory results after the official raw replay."""
from common import *
import csv
def name(z):return '/'.join(map(str,z['shape']))
def main():
    raw=json.loads(Path('raw_replay.json').read_text())
    rows=raw['checks']
    events=list(map(json.loads,Path('events.jsonl').read_text().splitlines()))
    core=sorted([z for z in rows if z['official']['lambda_eff']<47.],key=lambda z:z['e_c_mHa'])
    other=[z for z in rows if z not in core]
    assert len({name(z) for z in core})==len(core)==10
    for z in rows:
        path=ROOT/z['file']
        assert sha(path)==z['sha256']
        with np.load(path) as arrays:
            assert sorted(arrays.files)==sorted(['U','W','H1_I','H2_I','Hsym_lower'])
        cp=path.with_suffix('.json')
        fit=path.with_suffix('.fit.npz')
        dest=ROOT/'restart'/fit.name
        if fit.exists():
            assert not dest.exists()
            fit.rename(dest)
        assert sha(dest)==json.loads(cp.read_text())['fit_sha256']
        z['fit_restart']=dest.relative_to(ROOT).as_posix()
        z['file']=path.relative_to(ROOT).as_posix()
        z['replay']=path.with_suffix('.replay.json').relative_to(ROOT).as_posix()
        z['below238_at3217']=z['resources']['scenarios']['3217']<238000000
        z['eligible']=z['strict_continuous_pass'] and z['below238_at3217']
        z['trajectory']=[dict((k,x[k]) for k in ('stage','time','e_c_mHa','lambda_eff','E_gap','Lambda') if k in x)
                           for x in events if x['kind']=='snapshot' and x['shape']==z['shape']]
    gpu=list(csv.reader(Path('gpu.csv').read_text().splitlines()))
    peak_used=max(int(x[1]) for x in gpu)
    baseline=json.loads(Path('release.json').read_text())
    metrics=dict(allocator_peak_bytes=max(e.get('max_allocated',0) for e in events),
        reserved_peak_bytes=max(e.get('max_reserved',0) for e in events),sampled_board_peak_MiB=peak_used,
        estimated_increment_MiB=peak_used-246,sample_period_s=10,initial_board_MiB=246,release=baseline,
        peak_process_bytes=max(max(e['rss_peak'] for e in events),raw['peak_bytes']),replay_peak_bytes=raw['peak_bytes'],
        gpu_starts=[e for e in events if e['kind']=='start'],tests=[e for e in events if e['kind']=='test'])
    assert metrics['peak_process_bytes']<=900000000
    pins={str(f):sha(f) for f in Path('.').glob('*.py')}
    winners=[name(z) for z in core if z['eligible']]
    conditional=[name(z) for z in core if z['below238_at3217'] and 13.5<z['e_c_mHa']<=14.]
    out=dict(benchmark='FeMoCo76o113e',scope='Continuous chemistry, no angle table or certified circuit score',
        strict_at_3217=winners,near_gate_at_3217_needs_slope_check=conditional,primary=core,over_lambda=other,
        verified_count=len(rows),telemetry=metrics,raw_replay_sha256=sha('raw_replay.json'),input_hashes=raw['inputs'],
        code_sha256=pins,packed_inputs=json.loads(Path('inputs.json').read_text()))
    save('results.json',out)
    lines=['# FeMoCo76o113e · V9-TITAN #105', '',
        '**Continuous gate at 3,217 assumed CCX per pass**  '+(', '.join(winners) if winners else 'No qualifying shape')+'.','',
        'Each row is a float64 checkpoint evaluated on the freshly parsed FCIDUMP with the fixed shifts and unmodified Google vector evaluator. The one-body rows are the exact eigenvectors implied by that factorization. Seven-bit locking, a physical loader and certification remain unmeasured. No uploads were made.','',
        '## Wave 2 priorities','',
        '1. **24/63/24 for loader cost.** The 3,603 CCX scenario projects to 232.200M. With its replayed λ_eff, 3,761 CCX per pass still clears 238M, and 3,762 does not. Its continuous margins are only 0.028125 mHa and 0.000981 in λ_eff. Recheck both during locking.',
        '2. **15/95/29 for chemistry margin.** The warm-start error fell from 14.739914 to 12.475785 mHa. This leaves 1.024215 mHa below the screening cutoff. At 3,217 CCX it projects to 231.792M, but 3,603 projects to 246.478M. Target at most 3,380 CCX for a sub-238M result at the continuous λ_eff.',
        '',
        'The polished 9/127/48 control missed its 12.2 mHa target. Shrinking it to 46 copies still passed the chemistry gate. The 45-copy and 44-copy controls missed that gate. The 20/63/26 fit also missed the 20 mHa continuous limit. No claim is made about the best achievable error of any shape.',
        '', '## Lowest replayed error with λ_eff below 47','',
        '| R/B/C | e_c (mHa) | λ_eff | Λ | E_gap (Ha) | A | T_nl | Q | 3,217 (M) | 3,603 (M) | CCX <238M | CCX <244M |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for z in core:
        v=z['official']
        r=z['resources']
        pr=r['scenarios']
        h=r['thresholds']
        lines.append(f"| [{name(z)}]({z['file']}) | [{z['e_c_mHa']:.10f}]({z['replay']}) | {v['lambda_eff']:.10f} | {v['Lambda']:.9f} | {v['E_gap']:.10f} | {r['A']} | {r['T_nl']} | {r['Q']} | {pr['3217']/1e6:.4f} | {pr['3603']/1e6:.4f} | {h['238000000']['max_pass_ccx']} | {h['244000000']['max_pass_ccx']} |")
    lines+=['','The score projection is λ_eff × Q × (T_nl + 2p), with p the assumed CCX per pass. The cost model uses SpinFreeData_V1 with N = 76, χ = 10, β = 7, J = 5 and maximum loader width 128. Each integer ceiling in the last two columns is the largest p strictly under its target. The adjacent failing count is checked in [results.json](results.json). These projections hold continuous λ_eff fixed. Actual table cost and quantized error can change the ranking.','',
        '## Above the normalization limit','',
        '| R/B/C | e_c (mHa) | λ_eff | Stage |','|---|---:|---:|---|']
    for z in other:
        lines.append(f"| [{name(z)}]({z['file']}) | [{z['e_c_mHa']:.10f}]({z['replay']}) | {z['official']['lambda_eff']:.10f} | {z['stage']} |")
    lines+=['','## Verification and resource record','',
        f"The [independent replay](raw_replay.json) checked all {len(rows)} final files, including exploratory checkpoints. The largest discrepancy from packed e_c was {max(abs(z['packed_delta_mHa']) for z in rows):.3g} mHa. Maximum one-body error was {max(z['official']['error_1'] for z in rows):.3g} Ha.",
        '',f"The largest recorded Python working set was {metrics['peak_process_bytes']:,} bytes. CPU replay reached {raw['peak_bytes']:,} bytes. Peak allocated and reserved PyTorch GPU memory were {metrics['allocator_peak_bytes']/MIB:.1f} and {metrics['reserved_peak_bytes']/MIB:.1f} MiB. The highest 10-second board sample was {peak_used} MiB including the external allocation. The initial board reading was 246 MiB and the final one was {baseline['used_MiB']} MiB. Sampled board use includes any other GPU clients. See [GPU samples](gpu.csv), [exit check](release.json) and [training events](events.jsonl).",
        '', '## Method and limitations','',Path('method.md').read_text().strip(),'']
    Path('RESULTS.md').write_text('\n'.join(lines))
    print(len(core),len(rows),metrics['peak_process_bytes'],winners,conditional)
if __name__=='__main__':main()


