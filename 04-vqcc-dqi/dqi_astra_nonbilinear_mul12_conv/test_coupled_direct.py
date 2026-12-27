# SPDX-License-Identifier: Apache-2.0
from tensor import *
import subprocess
def main():
    d=json.loads((ROOT/'mixed.json').read_text())
    t=d['cross']+d['x']+d['y'];check(t)
    classic=[(a,b<<12,c) for a,b,c in json.loads((ROOT/'tower_terms.json').read_text())['terms']]
    check(classic)
    q=ROOT/'stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json'
    fr=[(b,a<<12,w) for a,b,w in json.loads(q.read_text())['terms']]
    assert len(fr)==62
    for i,j in combinations(range(24),2):
        a,b=(1<<i,1<<(j-12)) if i<12<=j else (0,0)
        assert value(fr,(1<<i)|(1<<j))==mul(a,b)|(mul(mul(a,a),b)<<12)
    cases={}
    def test(name,t,n,ref):
        assert len(t) and all(0<u!=v and v and w for u,v,w in t)
        assert not any(evaluate(t,n))
        for i,j in combinations(range(n),2):
            assert value(t,1<<i|1<<j)==ref(i,j),(name,i,j)
        # Products use unchanged controls and only XOR into a disjoint
        # destination. Reversing the CX/CCX schedule undoes the same ANF.
        cases[name]=dict(CCX=len(t),HMR=0,phase='identically zero',distinct_cross_terms=n*(n-1)//2,inputs=n)
    test('frobenius_pair',fr,24,lambda i,j:mul(1<<i,1<<(j-12))|(mul(mul(1<<i,1<<i),1<<(j-12))<<12) if i<12<=j else 0)
    test('shared_scalar',classic+[(x,y<<12,w<<12) for x,y,w in classic],36,
         lambda i,j:mul(1<<i,1<<(j%12))<<(0 if j<24 else 12) if i<12<=j else 0)
    test('dot',classic+[(x<<24,y<<24,w) for x,y,w in classic],48,
         lambda i,j:mul(1<<(i%12),1<<(j%12)) if i//24==j//24 and i%24<12<=j%24 else 0)
    test('xy_and_xy_squared',[(x,y,w|(mul(w,w)<<12)) for x,y,w in classic],24,
         lambda i,j:(lambda z:z|(mul(z,z)<<12))(mul(1<<i,1<<(j-12))) if i<12<=j else 0)
    lines=''.join(f'{i} {a} {b} {c}\n' for i,ts in enumerate((t,classic,fr)) for a,b,c in ts)
    (ROOT/'search/products.in').write_text(lines)
    print(cases,flush=True)
    (ROOT/'search/coupled.json').write_text(json.dumps(cases,indent=2))
    ans=subprocess.run([str(ROOT/'tmp/all_pairs.exe')],input=lines,text=True,stdout=subprocess.PIPE,check=True)
    print(ans.stdout)
    assert json.loads(ans.stdout)['pairs']==1<<24
    (ROOT/'search/all_pairs.json').write_text(ans.stdout)
if __name__=='__main__':main()
