# SPDX-License-Identifier: Apache-2.0
"""Combine immutable measurement receipts; no simulation control or candidate selection."""
from pathlib import Path
import math,hashlib,statistics,json
from trace_plan import minimal_relations,bits
root=Path(__file__).parent.resolve()
read=lambda p: json.loads((root/p).read_text(encoding="utf-8-sig"))
def sha(p):
    with (root/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
    (root/p).write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')
def sweep():
    rels=[(next(bits(c)),c.bit_length()-1) for c in minimal_relations(range(70,4096))]
    rows=[]
    for q in range(870,890):
        k=q-865-10
        if k<0:
            rows.append(dict(Q=q,feasible_for_fixed_scan=False,missing_ladder_wires=-k))
            continue
        end=[-1]*k
        checks=0
        if k:
            for a,z in rels:
                slot=min(range(k),key=end.__getitem__)
                if end[slot]<a:
                    end[slot]=z
                    checks+=1
        rows.append(dict(Q=q,feasible_for_fixed_scan=True,checks=checks,accumulators=k,static_T=44286-checks))
    assert rows[-1]['checks']==227
    res=read('dqi.resources.json')
    peaks={r['stage']:r['peak'] for r in res['stages'] if r['peak']>=889 and r['stage']!='chien'}
    assert peaks
    save('receipts/width.json',dict(only_for_this_schedule=True,unchanged_other_peaks=peaks,scan=rows))
    print(rows)
def aggregate():
    path='receipts/verify/'
    run=read(path+'verifier-run-0-1-2.json')
    data=[read(path+'official-'+str(i)+'.json') for i in range(3)]
    salt_names=['','dqi_draw_1','dqi_draw_2']
    assert [r['salt'] for r in run['draws']]==salt_names
    meta=read('dqi.resources.json')
    assert run['workers']==2 and sha('dqi.kmb')==meta['sha256']==run['circuit_sha256']
    assert run['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    result=[]
    for d,salt in zip(data,salt_names):
        assert d['circuit_sha256']==meta['sha256'] and d['verified_shots']==102400
        assert d['num_qubits']==889 and d['num_ops']==meta['ops']
        assert math.isclose(d['score'],d['toffoli_count']*d['num_qubits']**2*d['repetition_factor'],rel_tol=1e-12)
        assert sum(d['shot_operation_counts'][k] for k in ('CCX','CCZ','CSWAP'))/d['verified_shots']==d['toffoli_count']
        result.append(dict(salt=salt,**{k:d[k] for k in ('status','verified_shots','value_errors','phase_errors','score','toffoli_count','repetition_factor')}))
    table=read('receipts/counts/charged.json')
    assert table['digest']==meta['sha256'] and table['total']==data[0]['toffoli_count']
    scan=next(a for a in table['table'] if a['stage']=='chien')
    n=data[0]['verified_shots'];ccz=scan['gate_shots']['CCZ'];ccx=scan['gate_shots']['CCX']
    omitted=4026*n-ccz
    cost_extra=ccx-10*ccz+227*n
    assert cost_extra%5==0
    zt=cost_extra//5;zu=omitted-zt
    assert 0<=zu<=2*n and 0<=zt<=4024*n
    assert (44059*n-6*zt-11*zu)/n==scan['charged']
    stats=dict(sha256=meta['sha256'],source_sha256=sha('source.zip'),Q=meta['Q'],static_T=meta['static_T'],
        verified_shots=sum(d['verified_shots'] for d in data),passes=sum(r['status']=='PASS' for r in data),
        value_errors=sum(d['value_errors'] for d in data),phase_errors=sum(d['phase_errors'] for d in data),
        mean_T=statistics.mean(r['toffoli_count'] for r in data),mean_score=statistics.mean(r['score'] for r in data),
        first_draw_scan=dict(charged=scan['charged'],static=scan['static'],same_mask_saving=227-5*zt/n,
                             zero_mask_touched=zt/n,zero_mask_untouched=zu/n),draws=result)
    save('results.json',stats)
    print(json.dumps(stats,indent=2))
if __name__=="__main__":
    import sys
    if 'width' in sys.argv:sweep()
    else:aggregate()
