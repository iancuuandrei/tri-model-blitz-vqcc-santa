# SPDX-License-Identifier: Apache-2.0
"""DIV2 approximation search on the raw source emitter's final two row tops."""
from rotation_lp import *
from itertools import combinations
def carry_variant(j,flip=False):
    path=ROOT/'analysis/cap39.kmx'
    ops,hdr,xq=B.parse_kmx(path)
    text=[o.text for o in ops]
    a,b,w=ops[j].q
    h=ops[j+3].q[1]
    matches=[i for i,o in enumerate(ops) if 5200<i<19250 and o.q[:2]==(a,b) and o.code==B.C_CCX and
             ops[i+3].q==(o.q[-1],h) and ops[i+6].code==B.C_HMR and ops[i+7].code==B.C_CZ]
    assert len(matches)==2,matches
    for i in matches:
        text[i]=f'CX q{a} q{h}'+(f'\nX q{h}' if flip else '')
        text[i+1:i+8]=['']*7
    dst=path.with_name(f'carry{j}{"alt" if flip else ""}.kmx')
    dst.write_text('\n'.join(hdr+[o for o in text if o])+'\n',encoding='ascii',newline='\n')
    return dst
def find_charts():
    for j in (5280,5261):
        p=carry_variant(j)
        print('testing',j,flush=True)
        try:
            solve(p,ROOT/f'analysis/carry{j}',drop=1)
        except (RuntimeError,AssertionError) as e:
            print('not feasible',repr(e),flush=True)
if __name__=='__main__': find_charts()
