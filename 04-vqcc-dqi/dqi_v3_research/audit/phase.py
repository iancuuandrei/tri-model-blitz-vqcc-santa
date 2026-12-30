# SPDX-License-Identifier: Apache-2.0
"""Run the actual #76 phase-only callee with exact bit-sliced phases and formal HMR variables."""
from pathlib import Path
import sys, os, json
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source76'))
import phase17_component as module

def product(a,b):
    v=0
    for _ in range(6):
        if b&1:v^=a
        a=(a<<1) ^ (0x43 if a&32 else 0)
        b>>=1
    return v
def tr(x):
    v=0
    for _ in range(6):
        v^=x;x=product(x,x)
    assert v<2
    return v
def packed(fun):
    return int.from_bytes(bytes(sum(fun(j+k)<<k for k in range(8)) for j in range(0,4096,8)),'little')
class B:
    def __init__(self):
        self.x=[packed(lambda j:(j>>i)&1) for i in range(12)]
        self.inp=self.x[:]
        self.aux=0;self.peak=12;self.sign=0;self.cost=0;self.debt={};self.payers=[]
    @property
    def num_allocated_qubits(self):return len(self.x)
    def alloc_qubits(self,n):
        l=len(self.x);self.x.extend([0]*n);self.peak=max(self.peak,len(self.x))
        return list(range(l,l+n))
    def alloc_bits(self,n):
        assert n==1
        self.aux+=1
        return [-self.aux]
    def free(self,w):
        if w[0]<0:return
        assert list(w)==list(range(w[0],len(self.x))) and not any(self.x[w[0]:])
        del self.x[w[0]:]
    def cx(self,u,v):
        assert 0<=u and 0<=v and u!=v
        self.x[v]^=self.x[u]
    def cz(self,u,v):
        assert u!=v and min(u,v)>=0
        self.sign^=self.x[u]&self.x[v]
    def ccx(self,u,v,w):
        assert len({u,v,w})==3 and min(u,v,w)>=0
        self.x[w]^=self.x[u]&self.x[v]
        self.cost+=1
    def ccz(self,u,v,w):
        assert len({u,v,w})==3 and min(v,w)>=0
        if u<0:
            expr=self.x[v]&self.x[w]
            self.debt[u]^=expr
            self.payers.append(expr.bit_count())
        else:
            self.sign^=self.x[u]&self.x[v]&self.x[w]
            self.cost+=1
    def hmr(self,q,m):
        assert m<0 and m not in self.debt
        self.debt[m]=self.x[q]
        self.x[q]=0
def main():
    b=B()
    module.phase_trace_quotient_six(b,list(range(6)),list(range(6,12)))
    inverse=[0]+[next(y for y in range(1,64) if product(x,y)==1) for x in range(1,64)]
    want=packed(lambda j:tr(product(inverse[j&63],j>>6)))
    assert b.x==b.inp and b.sign==want and b.cost==17 and b.peak==21
    assert b.aux==len(b.debt)==9 and not any(b.debt.values()) and min(b.payers)>0
    result=dict(VERIFIED=dict(scope="inner #76 GF(64) phase callee only, modulus 0x43",pairs=4096,
                 hmr_variables=b.aux,formal_joint_cases=4096*(1<<b.aux),T=b.cost,
                 total_inner_wires=b.peak,inner_helpers=b.peak-12,wrong_inputs=0,wrong_constant_phases=0,
                 wrong_HMR_coefficients=0,nonzero_mask_errors_on_omitting_each_payment=b.payers))
    print(result)
    (ROOT/'audit/phase.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=="__main__":main()
