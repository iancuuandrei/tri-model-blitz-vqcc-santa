# SPDX-License-Identifier: Apache-2.0
"""Compare the two sealed source builds. Salts are fixed, samples depend on file hash."""
from pathlib import Path
from statistics import mean
from decimal import Decimal as D
import hashlib,json,csv
R=Path(__file__).resolve().parent
def read(n):return json.loads((R/n).read_text(encoding='utf-8-sig'))
def verify(left,right,plan):
    proof=read('receipts/combined900/verifier-run-0-1-2.json')
    assert all(proof[k]==left[k] for k in ('verifier_sha256','kickmix_sha256'))
    assert proof['circuit_sha256']==right['sha256']
    with (R/'stack/ablation/q900.kmb').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==right['sha256']
    assert [row['salt'] for row in proof['draws']]==right['salts']
    draws=[]
    for i,rec in enumerate(proof['draws']):
        sample=read(f'receipts/combined900/engine-{i}.json')
        native=read(f'receipts/combined900/official-{i}.json')
        keys=('status','circuit_sha256','verified_shots','num_qubits','value_errors','phase_errors','toffoli_count','max_toffoli_count','score')
        assert all(sample[k]==native[k]for k in keys)
        assert sample['salt']==rec['salt']==left['official'][i]['salt']
        assert native['circuit_sha256']==right['sha256'] and native['verified_shots']==102400 and native['num_qubits']==900
        draws.append(dict(salt=rec['salt'],**{k:native[k]for k in keys}))
    assert mean(x['score']for x in draws)==right['mean_cost']
    assert mean(x['toffoli_count']for x in draws)==right['mean_T']
    assert sum(x['value_errors']+x['phase_errors']for x in draws)==right['errors']
    delta=left['mean_T']-right['mean_T']
    breakeven=left['mean_T']*(1-(889/900)**2)
    result=dict(official=draws,verified_shots=right['shots'],errors=right['errors'],mean_T=right['mean_T'],mean_price=right['mean_cost'],
        passes_zero_error_rule=right['errors']==0 and all(r['status']=='PASS' for r in draws),static_T=plan['combined_static_T'],
        cache_saving=plan['cache_saving'],wider_reciprocal_saving=plan['inverse_saving'],verified_delta_T=delta,
        needed_for_parity=breakeven,share_of_required_saving=delta/breakeven,mean_price_increase=right['mean_cost']-left['mean_of_full_prices'],
        circuit_sha256=right['sha256'],paired_engine_match=True,file='stack/ablation/q900.kmb')
    with (R/'width_stages.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['stage','parent_Q889_charged','combined_Q889_charged','combined_Q900_charged','Q889_to_Q900_saved','Q889_to_Q900_static_saved'])
        def amount(row):return D(sum(row['gate_shots'].values()))/D(102400)
        tables=[read(f'receipts/{k}/charged.json') for k in ('parent','combined_counts','width_counts')]
        assert tables[1]['digest']==left['circuit_sha256'] and tables[2]['digest']==right['sha256']
        assert tables[2]['total']==draws[0]['toffoli_count']
        for a,b,c in zip(*(data['table'] for data in tables),strict=True):
            assert a['stage']==b['stage']==c['stage']
            writer.writerow([a['stage'],amount(a),amount(b),amount(c),amount(b)-amount(c),b['static']-c['static']])
    return result

