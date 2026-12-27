# SPDX-License-Identifier: Apache-2.0
"""Counterfactual replays of the two regularity assumptions. Run sample63.py first."""
import json,sys,types
import diagnose63 as d
from diagnose63 import M,v,src
from chart63 import places,schedule
def solve(S,t):
    # Recover the minimal monic recurrence of the supplied 70 samples using
    # their known weight. Nonzero distinct positions make this matrix regular.
    A=[S[i:i+t+1]for i in range(t)]
    for i in range(t):
        k=next(j for j in range(i,t)if A[j][i])
        A[k],A[i]=A[i],A[k]
        v=M.inv(A[i][i]); A[i]=[M.mul(v,x) for x in A[i]]
        for k,r in enumerate(A):
            if k!=i and r[i]:A[k]=[x^M.mul(r[i],y)for x,y in zip(r,A[i])]
    L=[r[-1] for r in A]+[1]
    assert all(not M._xor(M.mul(x,y) for x,y in zip(L,S[i:]))for i in range(70-t))
    return L
def checked(r,p):
    z=d.trace(r,p)
    G=v.data8([None]+r["shifted"])[0]
    L=solve(r['shifted'],r['weight'])
    O=M.trim(M.pmod(M.pmul(G,L),v.U))
    assert len(O)<=r['weight']
    A=z["Nf"];B=z['Df']
    z['ratio_exact']=not M.trim(M.padd(M.pmul(A,L),M.pmul(B,O)))
    z['padded']=not M.trim(M.pmod(B,L))
    z['squarefree']=len(v.C.pgcd(B,v.C.deriv(B)))==1
    z['regular']=bool(z['rt'].startswith('ret_ok') and z['place'][0]=='ok' and z['ratio_exact'] and z['padded'] and z['squarefree'])
    if z['place'][0]!='ok':
        phase=z['place'][1]
        z['zero_at_level']=z['place'][0]
        z['zero_denominator']='B modulo quadratic' if phase=='first' else 'C modulo quadratic'
    z['isolated_second']=[i for i in z['zero_head'] if i%2==0 and i<r['weight']]
    z['lost_heads']=[]
    for i in z['isolated_second']:
        assert i-1 in z['bad'];z['lost_heads'].append(i-1)
    return z
def main():
    old=d.order
    sys.modules['kickmix']=types.SimpleNamespace(GF2Field=lambda w:types.SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:M.EXP[(M.LOG[x]*n)%4095],primitive_element=2))
    from extract_factor_order import _options
    seq=schedule(_options())
    orig=tuple(range(2048,2056))
    report=dict(control_order=old,proposed_order=seq,control_places=orig,proposed_places=places(),cases=[])
    for r in json.loads((src/'tmp/controls.json').read_text()):
        f={}
        for name,ids,p in [('control',old,orig),('extract_only',seq,orig),('converter_only',old,places()),('both',seq,places())]:
            d.order=ids
            f[name]=checked(r,p)
        print(r['batch'],r['lane'],r['weight'],[x['regular'] for x in f.values()],f['control']['ratio_exact'],f['control']['squarefree'],f['control']['isolated_second'],f['control']['place'][:2])
        report['cases'].append(dict(batch=r['batch'],lane=r['lane'],weight=r['weight'],**f))
    for k in ('control','extract_only','converter_only','both'):
        report[k]=sum(c[k]['regular'] for c in report['cases'])
    (src/'receipts/isolation63.json').write_text(json.dumps(report,indent=2))
    assert [report[k] for k in ('control','extract_only','converter_only','both')]==[0,3,2,5]
if __name__=="__main__":main()
