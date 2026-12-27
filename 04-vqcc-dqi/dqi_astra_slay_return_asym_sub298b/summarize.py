# SPDX-License-Identifier: Apache-2.0
"""A run is admissible only when its paired, full-size Google checks agree."""
import json, csv, hashlib,statistics,os
from pathlib import Path
from decimal import Decimal as D
root=Path(__file__).resolve().parent
def read(p):return json.loads((root/p).read_text(encoding='utf-8-sig'))
def save(p,obj):(root/p).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    directory='receipts/combined/'
    full=read(directory+'verifier-run-0-1-2.json')
    runs=[]
    circuit=root/'stack/local/first.kmb'
    identity=sha(circuit)
    metrics=read('stack/local/first.resources.json')
    assert full['circuit_sha256']==metrics['sha256']==identity==read('stack/lowering.json')['sha256']
    assert metrics['static_T']==332413 and metrics['Q']==889
    assert len(full['draws'])==3 and len(set(d['salt'] for d in full['draws']))==3
    assert full['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert full['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    for i,d in enumerate(full['draws']):
        rust=read(directory+f'engine-{i}.json')
        native=read(directory+f'official-{i}.json')
        assert rust['salt']==d['salt'] and d['draw']==i and rust['engine']=='0.6.0'
        names=('status','circuit_sha256','verified_shots','num_qubits','value_errors','phase_errors','toffoli_count','max_toffoli_count','score')
        assert all(rust[k]==native[k] for k in names)
        assert native['circuit_sha256']==identity and native['verified_shots']==102400 and native['num_qubits']==889
        runs.append(dict(salt=d['salt'],**{k:native[k] for k in names}))
    shots=sum(d['verified_shots'] for d in runs)
    ve=sum(d['value_errors']for d in runs)
    pe=sum(d['phase_errors']for d in runs)
    sweep=read(directory+'sweep.json')
    assert sweep['errors']==ve+pe and shots==sweep['shots']==307200
    avg=statistics.mean(r['toffoli_count'] for r in runs)
    score=statistics.mean(r['score']for r in runs)
    assert score==sweep['mean_cost'] and avg==sweep['mean_T']
    admitted=(ve+pe==0 and all(r['status']=='PASS' for r in runs))
    parent=D('332790.773291015625')
    parent_price=313315245505.4721
    ref=read('receipts/reference.archived.json')['score']
    name='dqi.kmb' if admitted else 'candidate.kmb'
    alias=root/name
    if not alias.exists():os.link(circuit,alias)
    assert alias.samefile(circuit)
    report=dict(file=name,circuit_sha256=identity,static_T=metrics['static_T'],num_ops=metrics['ops'],Q=metrics['Q'],
        verifier_sha256=full['verifier_sha256'],kickmix_sha256=full['kickmix_sha256'],
        official=runs,paired_engine_match=True,unique_shots=shots,errors=ve+pe,value_errors=ve,phase_errors=pe,
        empirical_upper95=sweep['upper95'],passes_zero_error_rule=admitted,
        mean_T=avg,mean_of_full_prices=score,price_stddev=statistics.stdev(r['score'] for r in runs),
        mean_speedup_vs_archived_google=ref/score,default_speedup_vs_archived_google=ref/runs[0]['score'],
        default_T_reduction_vs_parent=float(parent)-runs[0]['toffoli_count'],default_price_saving=parent_price-runs[0]['score'],
        T_reduction_to_tie_304_51B_at_zero_errors=avg-304.51e9/(889**2*1.1912604648115832),
        price_gates={str(t):admitted and score<t*1e9 for t in (313.315,304.51,300,295)},
        target_mean_T_reached=avg<=322000,uploaded=False)
    save('results.json',report)
    dest=root/'receipts/combined_counts/charged.json'
    if dest.exists():
        charged=read(dest)
        assert charged['digest']==identity and charged['total']==runs[0]['toffoli_count']
        tmp=root/'receipts/parent/charged.json'
        old={r['stage']:r for r in read(tmp)['table']} if tmp.exists() else {}
        with (root/'combined_stages.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['stage','static','charged_default','saved_from_parent_default'])
            for row in charged['table']:
                stage=row['stage']
                def exact(r): return D(sum(r['gate_shots'].values()))/D(102400)
                w.writerow([stage,row['static'],str(exact(row)),str(exact(old[stage])-exact(row)) if stage in old else ''])
    print(json.dumps({k:v for k,v in report.items()if k!='official'},indent=2))
if __name__=='__main__':main()

