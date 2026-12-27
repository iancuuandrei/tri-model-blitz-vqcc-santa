# SPDX-License-Identifier: Apache-2.0
"""CPU smoke tests, provenance and an independent recomputation of the cost sweep."""
import sys,math,csv,json
from readback import HERE,digest,np,OFFICIAL,PINS,ref,dm
from resources import cp,COST_PIN,VERIFY_PIN
from gauge import test
from collections import Counter
import ast
def main():
    for path in HERE.glob("*.py"):
        ast.parse(path.read_text())
    assert digest(cp.__file__)==COST_PIN and digest(OFFICIAL/"verify.py")==VERIFY_PIN
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),
                      checker=digest(dm.__file__),reference=digest(ref.__file__))
    print("Source syntax and official pins verified",PINS,COST_PIN,VERIFY_PIN)
    data=list(csv.DictReader((HERE/"costs.csv").open()))
    rows={tuple(int(v[k]) for k in ("R","B","C","J")):v for v in data}
    shapes={(r,b,c) for r,b,c,j in rows}
    assert len(rows)==len(data)==6*len(shapes)==936
    assert all((r,b,c,j) in rows for r,b,c in shapes for j in range(5,11))
    groups=Counter(b for _,b,_ in shapes)
    assert groups=={63:99,95:35,111:18,127:4}
    count=0
    for r,b,c in shapes:
        x=cp.SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
        a=x.outer_state_prep_qubit_cost()
        h=x.inner_state_prep_qubit_cost()
        t=x.outer_state_prep()+x.inner_state_prep()+x.givens_rotations()
        n=76+r*b
        s=(n-1).bit_length()
        for j in range(5,11):
            v=rows[r,b,c,j]
            width=j*7
            q=a["persistent"]+h["persistent"]+width+max(a["temporary"],h["temporary"],128-s-width)
            assert (q,t,n,s)==tuple(int(v[k]) for k in ("Q","T_without_loaders","addresses","selection_qubits"))
            # Positive root of x(x+2s+w)=(n-s-1)w, evaluated in the rationalized form.
            root=2*(n-s-1)*width/(math.hypot(2*s+width,2*math.sqrt((n-s-1)*width))+2*s+width)
            per=(74//j+1)*root
            for key,ratio in (("model_neon_score",1.20),("model_48_score",1.49)):
                assert math.isclose(46.925*q*(t+2*per*ratio),float(v[key]),rel_tol=2e-15)
                assert float(rows[r,b,c,10][key])<=float(v[key])
            for m in (225,240,243.73):
                k=int(v[f"ccx_per_pass_strict_sub_{m}M"])
                assert 46.925*q*(t+2*k)<m*1.e6<=46.925*q*(t+2*k+2)
            for refj,key in ((j,"beats_same_J"),(10,"beats_baseline_J10")):
                assert int(v[key])==int(all(float(v[k])<float(rows[11,127,37,refj][k]) for k in ("model_neon_score","model_48_score")))
        count+=int(rows[r,b,c,10]["beats_baseline_J10"])
    assert count==81
    print("All 936 entries verified, 81 shapes beat the J=10 baseline under both assumptions")
    print("Sweep SHA-256",digest(HERE/"costs.csv"))
    test()
    assert "torch" not in sys.modules
if __name__=="__main__": main()
