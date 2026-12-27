# SPDX-License-Identifier: Apache-2.0
"""Exact dimensions for postponing the locator updates along the eight-level S3 walk."""
from pathlib import Path
import json
from chart63 import places
from diagnose63 import M
def rank(X):
    piv={}
    for col in X:
        col=list(col)
        for i in sorted(piv):
            if col[i]:
                col=[x^M.mul(col[i],y) for x,y in zip(col,piv[i])]
        if any(col):
            j=next(i for i,v in enumerate(col)if v)
            piv[j]=[M.div(x,col[j]) for x in col]
    return len(piv)
def main():
    rows=[]
    for i,d in enumerate(places()):
        n=17-2*i;t=n-2
        # Perturb C by m R. Both original residues, the two ratios and their
        # inverses are held fixed. Delta E=qR. The basis q=1,X generates the
        # full coefficient space with deg R<t-1, projected at the next child.
        e_basis=[[int(h==j+k)for h in range(t)]for j in range(2)for k in range(t-1)]
        for idx,u in enumerate(e_basis):
            r=[0]*(idx%(t-1))+[1];q=[0]*(idx//(t-1))+[1]
            den=[d,1,1]
            value,rest=M.pdivmod(M.pmul(q,M.pmul(den,r)),den)
            assert not M.trim(rest) and M.trim(value)==M.trim(u)
        assert rank(e_basis)==(t if i<7 else 0)
        row=dict(i=i,n=n,words=t,full_perturbation_span=rank(e_basis),late_pivot_auxiliary=12 if i==7 else 24)
        if i<7:
            m2=[places()[i+1],1,1]
            def chart(u):
                return (M.pmod(u,m2)+[0,0])[:2]+[M.peval(u,32+k)for k in range(t-2)]
            views=[chart(u)for u in e_basis]
            dims=rank([x[:2]for x in views]),rank([x[2:]for x in views]),rank(views)
            assert dims==(2,t-2,t)
            # Zero at the pivot, nonzero at every child evaluation point.
            z=chart(m2)
            assert z[:2]==[0,0] and all(z[2:])
            row.update(next_pivot_rank=dims[0],tail_rank=dims[1],joint_rank=dims[2],
                       same_pivot_witness=m2,witness_chart=z,unchanged_child_peak_if_additive_temporary=865+24+24)
        rows.append(row)
    report=dict(levels=rows,statement="The next denominator is insufficient as a substitute for the complete E update. No invertible linear rebasing can lose the tail. The 913 peak is specific to a standalone additional temporary plus the current child. This is not a bound for another child implementation.")
    print([x.get('joint_rank')for x in rows])
    Path('receipts/virtual63.json').write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
