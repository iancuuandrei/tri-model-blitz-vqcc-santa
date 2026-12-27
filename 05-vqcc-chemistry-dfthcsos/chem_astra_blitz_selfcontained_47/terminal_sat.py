# SPDX-License-Identifier: Apache-2.0
"""SAT-guided terminal basis selection with exact quadratic phase closure.

The terminal map has 92 rows, each six bits. Parameterize it by the right
kernel of every last-window operand, selector, and immutable input. SAT
searches masks retaining early high and low products. Reject a model until
the full phase tower has been built and the pivot changes re-solved.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path('.deps').resolve()))
import z3
import encode_points as ep
from point_search import *
from copy import deepcopy
def terminal(d,record):
    W=d['W'];Q=span(W);end=record['stages'][-1]
    cols=[solve(Q,delta(p))>>1 for p in d['points']]
    cols.extend(1<<j for j in range(11))
    for j in end['ids']:
        cols.extend(solve(Q,x)>>1 for x in d['P'][j])
    K=perp([v&((1<<92)-1) for v in cols],92)
    base=end['map']
    def certify(m):
        assert all(mul(v&((1<<92)-1),m)==v>>92 for v in cols)
    certify(base)
    if not K:return
    var=[z3.BitVec('free'+str(j),6) for j in range(len(K))]
    rows=[reduce(xor,(var[j] for j,q in enumerate(K)if q>>i&1),z3.BitVecVal(z,6))for i,z in enumerate(base)]
    s=z3.SolverFor('QF_BV');s.set('random_seed',413)
    s.add(z3.Or([x!=0 for x in var]))
    # Preserve the last stage's static update budget under the same pivot.
    par=record['parity']
    def change(a):
        if not par:return a
        lead=next(bits(par));r=par^(1<<lead)
        return a^sum(((a>>j)&1)<<lead for j in bits(r)) if r.bit_count()==1 else a^(odd(a&r)<<lead)
    old=record['stages'][-2]['map']
    active=reduce(lambda x,y:x|y,[change(a^b) for a,b in zip(base,old)],0)
    for j in range(6):
        if active>>j&1:continue
        rel=par if par and next(bits(par))==j else 1<<j
        for a,b in zip(rows,old):
            z=reduce(xor,(z3.Extract(i,i,a)for i in bits(rel)))
            s.add(z==odd(b&rel))
    # A product of early address wires is directly phase-erasable. Search
    # maximal protected prefixes in two orderings and test actual closure.
    for o in ([*range(22,32),*range(11,22)],[*range(11,22),*range(22,32)]):
        for n in range(min(len(o),len(K)+1),max(-1,len(K)-4),-1):
            s.push();s.add([rows[i]==0 for i in o[:n]])
            answer=s.check()
            if answer==z3.sat:
                sol=s.model()
                m=[sol.eval(x,model_completion=True).as_long()for x in rows]
                certify(m)
                r=deepcopy(record)
                r['stages'][-1]['map']=m
                r['cost']-=active.bit_count()
                r['cost']+=reduce(lambda x,y:x|y,[change(a^b)for a,b in zip(m,old)],0).bit_count()
                r['sat']=dict(kernel=len(K),protected=o[:n],model_changed=m!=base)
                yield r
            s.pop()
def process(root,k,dest):
    ep.BASE=root
    d=json.loads((root/f'point{k}.json').read_text())
    source=json.loads((root/f'schedule{k}.json').read_text())
    checked=0;failed=0
    for r in [*terminal(d,source),source]:
        checked+=1
        try:report=ep.materialize(k,r,dest)
        except (ValueError,AssertionError,StopIteration):
            if r is source:raise
            failed+=1
            continue
        report.update(sat=r.get('sat'),tested=checked,rejected=failed)
        (dest/f'stat{k}.json').write_text(json.dumps(report,indent=2)+'\n')
        print('terminal',report,flush=True)
        return
if __name__=='__main__':
    root=Path(sys.argv[1]);dest=root/'compiled';dest.mkdir(exist_ok=True)
    for k in map(int,sys.argv[2:]):process(root,k,dest)
