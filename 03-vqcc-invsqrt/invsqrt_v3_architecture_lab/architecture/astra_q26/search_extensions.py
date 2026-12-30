"""Bounded exact search for simple SOP completions of the partial q26 function.

The 65 unobserved eight-bit addresses are don't-cares. SymPy's SOPform uses
Quine-McCluskey minimization to cover the on-set while choosing any don't-care
completion that helps the two-level AND/OR form. This is a bounded search over
that representation only, not over arbitrary reversible circuits.
"""
import json,sys,time
from pathlib import Path
from sympy import symbols
from sympy.logic.boolalg import SOPform, POSform, And, Or, Not

root=Path(__file__).parent
data=json.loads((root/'support.json').read_bytes())
vs=symbols('a0:8')
ones=[i for i,v in data['truth_on_reachable'].items() if v]
zeros=[i for i,v in data['truth_on_reachable'].items() if not v]
start=time.monotonic()
sop=SOPform(vs,[[int(i)>>j&1 for j in range(8)] for i in ones],
            [[i>>j&1 for j in range(8)] for i in range(256) if str(i) not in data['truth_on_reachable']])
pos=POSform(vs,[[int(i)>>j&1 for j in range(8)] for i in ones],
            [[i>>j&1 for j in range(8)] for i in range(256) if str(i) not in data['truth_on_reachable']])
def terms(expr,op):
    return list(expr.args) if isinstance(expr,op) else [expr]
def literals(term):
    return list(term.args) if isinstance(term,And) else [term]
def verify(expr):
    for i,b in data['truth_on_reachable'].items():
        env=dict(zip(vs,[int(i)>>j&1 for j in range(8)]))
        assert int(bool(expr.subs(env)))==int(b)
def serialize(expr):
    return str(expr).replace('~','NOT ')
verify(sop);verify(pos)
out={'method':'SymPy SOPform/POSform exact Quine-McCluskey on reachable truth table, treating absent addresses as dont-cares',
 'reachable':len(data['truth_on_reachable']),'dont_cares':256-len(data['truth_on_reachable']),
 'sop':serialize(sop),'sop_cubes':len(terms(sop,Or)),
 'sop_literals':sum(len(literals(t)) for t in terms(sop,Or)),
 'pos':serialize(pos),'pos_clauses':len(terms(pos,And)),
 'pos_literals':sum(len(t.args) if isinstance(t,Or) else 1 for t in terms(pos,And)),
 'elapsed_seconds':time.monotonic()-start,
 'scope':'exact minimum two-level SOP/POS representation under the chosen minimizer; not a minimum reversible AND/XOR circuit'}
(root/'extension_search.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
