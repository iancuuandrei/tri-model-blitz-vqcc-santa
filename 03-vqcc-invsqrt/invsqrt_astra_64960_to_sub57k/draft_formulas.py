# SPDX-License-Identifier: Apache-2.0
"""Author the human-readable polynomial identities for the inherited DAGs."""
from pathlib import Path
import json
from program import program
from logic import factors
import sys
ROOT=Path(__file__).resolve().parent
load=lambda x:json.loads((ROOT/'analysis'/x).read_text())
lines=['# SPDX-License-Identifier: Apache-2.0',
       '"""Production XOR-AND witnesses. The variables name binary digits. See NOTICE.',
       'The expressions are evaluated symbolically to build the product graphs.',
       'Replay on the arithmetic care sets is independent of the Boolean synthesis search.',
       '"""',
       'from polynomial import graph','']
def generate(name,p,vars):
    args=list(vars)
    lines.extend(['@graph','def '+name+'('+', '.join(vars)+'):'])
    def xor(ids):
        return ' ^ '.join('1' if i==-1 else args[i] for i in ids) or '0'
    for i,g in enumerate(p['gates']):
        ng=f'm{i}'
        lines.append('    '+ng+' = ('+xor(g['left'])+') & ('+xor(g['right'])+')')
        args.append(ng)
    lines.extend(['    return '+', '.join(xor(o) for o in p['outputs']),''])
for name in ['w22','w23','w24','q18','q19','q20']:
    p=program(name)
    generate(name,p,p['inputs'])
for key,d in load('decisions.json').items():
    generate('frame'+key,d,d['inputs'])
generate('lift',load('lift.json'),['carry0','carry1','fold2','fold3','fold4'])
p=load('w23_nested.json')
lines.extend(['# Shannon decomposition for the one-spare high digit.',
              'def high_forms(q21, q20, q19, q18, q17, w22):'])
vs=['q21','q20','q19','q18','q17','w22']
def emit_sum(terms):
    return ' ^ '.join('('+ ' & '.join(vs[k] for k in term) +')' if term else '1' for term in terms)
for i,f in enumerate(p['forms']):
    lines.append('    f'+str(i)+' = '+emit_sum(f))
lines+=['    return f0,f1,f2','', 'selectors = '+repr(p['select']),'']
lines.append('# Conditional carry after lifting the signed quotient.')
for i,br in enumerate(load('residue.json')):
    def op(z):return '(\x20'+' ^ '.join('1' if i<0 else 'x'+str(i) for i in z)+' )'
    lines.append(f'def cofactor{i}(x0,x1,x2,x3,x4,x5,x6):')
    for j,(a,b) in enumerate(br['hidden']):
        lines.append('    x'+str(j+7)+' = '+op(a)+' & '+op(b))
    lines+=['    return '+op(br['linear'])+' ^ '+' ^ '.join('('+op(a)+' & '+op(b)+')' for a,b in br['products']),'']
lines+=['# Six-bit cofactor skeletons for deterministic binary interpolation.',
        'hidden0 = '+repr(load('residue.json')[0]['hidden']), 'hidden1 = '+repr(load('residue.json')[1]['hidden']),
        'projection_order = '+repr(load('orders.json')[2]),'']
(ROOT/'formulae.py').write_text('\n'.join(lines),encoding='utf8',newline='\n')
