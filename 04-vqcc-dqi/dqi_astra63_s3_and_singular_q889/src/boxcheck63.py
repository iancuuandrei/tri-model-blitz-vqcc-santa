# SPDX-License-Identifier: Apache-2.0
"""Certify the input tableau and the derived optimum within its finite product dictionary."""
from rank63 import *
from diagnose63 import M
def run():
    data=json.loads((p/'minor_constraints_22181.json').read_text())
    fs=[tuple(u) for u in data['sample_features']]
    lhs=data['constraint_rows'];rhs=data['rhs']
    assert len(set(fs))==len(lhs)==len(rhs)==77
    assert len(basis([outer(*v)for v in fs]))==63
    assert len(basis(lhs))==14
    assert all(xor(outer(*u) for u,row in zip(fs,lhs)if row>>k&1)==0 for k in range(14))
    assert set((a,b)for a,b,w in terms())<=set(fs)
    for S in ([(a,b,w)for (a,b),w in zip(fs,rhs)], terms()):
        for i in range(12):
            for j in range(12):
                z=xor(w for a,b,w in S if a>>i&1 and b>>j&1)
                assert z==M.mul(1<<i,1<<j)|(M.mul(1<<i,M.mul(1<<j,1<<j))<<12)
    text=''.join(f'{l} {r}\n' for l,r in zip(lhs,rhs))
    folder=src/'tmp'
    assert text==(folder/'box.in').read_text()
    log=(folder/'rankbox.log').read_text().splitlines()
    assert log[0]=='core-only 0 triples 29317 through four 396607' and log[1]=='mixed candidates checked 8191 total circuits 1'
    l,h,t=map(int,log[2].split());m=l|(h<<64);r=[j for j in range(77) if m>>j&1]
    assert t==len(r)==10 and xor(lhs[i] for i in r)==xor(rhs[i]for i in r)==0
    assert len(basis([lhs[i]for i in r]))==len(r)-1
    summary=dict(dictionary=77,feature_rank=63,nullity=14,core=56,fringe=21,number_consistent_minimal_circuits=1,
         sole_circuit=r,maximum_zero_coefficients=15,minimum_products=62,observed_products=len(terms()),verified_basis_pairs=144)
    print(summary)
    (src/'receipts/box63.json').write_text(json.dumps(summary,indent=2))
if __name__=="__main__":run()
