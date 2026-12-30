# SPDX-License-Identifier: Apache-2.0
"""Install the fourth exact suffix variant with a fresh post classifier."""
from foldkey import *
def read(k):return json.loads((BASE/f'receipts/{k}.json').read_text())
def change(p,pairs):
    s=p.read_text()
    for before,after in pairs:
        assert before in s,before
        s=s.replace(before,after)
    p.write_text(s,encoding='utf8',newline='\n')
def stencil(z,info):
    cfg={}
    for step,j in info['taps']:cfg.setdefault(step,[]).append(j)
    coord=info['fit']['support'];dual={x for x,s,v in info['fit']['dual']}
    # Put positive-dual coordinates last. Then the first 33 rows are invertible.
    coord=sorted(coord,key=lambda e:e[0] in dual)
    assert len(coord)==34 and len(set(k for k,r in coord))==34
    bd=[(k,s) for k,(j,s) in enumerate(coord) if j not in dual]
    t=z/'angles.py'
    s=gap(t.read_text(),'WITNESS=','def solve(', 'WITNESS='+repr(tuple(x for x,_ in coord))+'\nBOUNDARY='+repr(bd)+'\n\n')
    t.write_text(s,encoding='utf8',newline='\n')
    t=z/'idle.py'
    s=gap(t.read_text(),'TAPS =','def tap(', 'TAPS = '+repr({j:tuple(v)for j,v in cfg.items()})+'\n\n')
    t.write_text(s,encoding='utf8',newline='\n')
    return len(info['taps'])
def post(z,st):
    t=z/'scale.py';s=t.read_text()
    n,*p=st['first'];q=st['second']
    s=gap(s,'POST_Q1 =','def _pack(',f'''POST_Q1 = {tuple(p)!r}
# Affine split on the {n} retained high-scale inputs, with a quadratic
# on the selected side. The emitter implements the factored form.
POST_Q2_STUMP = {tuple(q)!r}

def expanded_q2(n):
    from itertools import product
    base,control,leaf,u,v=POST_Q2_STUMP
    def terms(k):
        return [(() if i==0 else (i-1,)) for i in range(n+1) if k>>i&1]
    result=set(terms(base))
    for group in ((control,leaf),(control,u,v)):
        for t in product(*(terms(k)for k in group)):
            result.symmetric_difference_update([tuple(sorted(set().union(*t)))])
    return [],sorted(result)


''')
    s=s.replace('q2 = _solve_post_q2(post, q1[1], (k_orig >= 8).astype(int), POST_Q2_L)','q2 = expanded_q2(len(post))')
    assert 'POST_Q2_L' not in s and 'q2 = expanded' in s
    t.write_text(s,encoding='utf8',newline='\n')
    return p,q
def tail4(z):
    change(z/'bm.py',[('if j in (3, 4):','if j == 3:'),('Astra #69. Tail steps 5 and 6 both take the first','Tail steps 4 through 6 use the first'),('discarded divisor digit. Step 5 loses one full carry.','discarded divisor digit without the virtual low position.')])
    change(z/'numeric.py',[('def main(q, u):','def main(q, u, mux_stop=3):'),('# Astra #69. The fifth tail step takes the same rounding rule as the sixth.','# The fourth step also uses the nearest discarded divisor bit.'),('if i <= 4','if i <= mux_stop')])
    change(z/'exception.py',[('from numeric import M, main, reference','from numeric import M, main as quotient, reference\n\ndef main(q,u):\n    # The original small input targets use the earlier fourth rounding digit.\n    return quotient(q,u,mux_stop=4)')])
    change(z/'verify_logic.py',[('POST Q1(1)&Q2(3)','POST Q1 and cubic Q2')])
def make(tag='key8',src='soft65_129',parent='key7'):
    info=read(src)['winner']
    st=read('stump65_'+src);meta=read(parent+'_basis')
    assert st['name']==src
    z=project(tag,parent)
    tail4(z);stencil(z,info)
    a,b=post(z,st)
    meta.update(model=info,POST_Q1=a,POST_Q2_STUMP=b,round4=True,from_calibration=src)
    meta.pop('POST_Q2_L',None)
    write(tag+'_basis',meta)
if __name__=='__main__':make(*sys.argv[1:])
