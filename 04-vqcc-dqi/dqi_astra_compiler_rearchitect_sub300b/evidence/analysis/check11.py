# SPDX-License-Identifier: Apache-2.0
"""Independent per-receipt comparison, using the analytic zero-failure bound."""
from pathlib import Path
import math,hashlib,json,decimal
from decimal import Decimal as D
from provision import sha
def read(p):return Path(p).read_text()
def load(p):return json.loads(read(p),parse_float=D)
decimal.getcontext().prec=72
expected=load('expected.json')
key=expected['sha256']
base=Path('receipts')/key[:16]
n=102400
def score_check(r):
    assert r['circuit_sha256']==key and r['num_qubits']==889 and r['max_toffoli_count']==expected['static_T']
    assert r['verified_shots']==n and r['status']=='PASS'
    assert r['num_ops']==expected['ops']
    assert (r['value_errors'],r['phase_errors'])==(0,0)
    assert r['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert r['workers']==2
    gate_shots=sum(r['shot_operation_counts'][k] for k in ('CCX','CCZ','CSWAP'))
    T=D(gate_shots)/n
    eps=D(1)-(D(2).ln()*D(-128)/n).exp()
    factor=-D(2).ln()/(D('0.5')+D(2)*eps.sqrt()).ln()
    score=factor*D(889)**2*T
    assert abs(T-r['toffoli_count'])<D('1e-8')
    assert abs(eps-r['effective_error_rate'])<D('1e-14')
    assert abs(score-r['score'])<D(1)
    return dict(salt=r['salt'],gate_shots=gate_shots,T=str(T),score=str(score),absolute_discrepancy=str(abs(score-r['score'])))
def run():
    assert sha(Path('dqi.kmb'))==key
    data={}
    for implementation,ct in [('engine',5),('official',3)]:
        rows=[load(base/f'{implementation}-{i}.json') for i in range(ct)]
        items=[score_check(r) for r in rows]
        print(implementation,ct,'verified draws',sum(D(m['score'])for m in items)/ct)
        if implementation=='official':
            for i,r in enumerate(rows):
                v=load(base/f'engine-{i}.json')
                for k in ('score','circuit_sha256','verified_shots','toffoli_count','phase_errors','value_errors','num_ops','num_qubits','salt'):
                    assert r[k]==v[k],k
                assert r['command'][-4:]==['--max-workers','2','--salt',r['salt']]
        data[implementation]=items
    (base/'independent.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':run()
