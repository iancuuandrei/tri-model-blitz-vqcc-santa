"""Replay all eight possible HMR outcomes on the emitted DAG over GF4 x GF16."""
import safety,itertools,sys,json
from pathlib import Path
import wires
sys.modules['kickmix']=wires
wd=Path(__file__).resolve().parent
sys.path.insert(0,str(wd/'patched'))
from kernel68 import xor_dag
class Trace:
    def __init__(self):
        self.ops=[];self.live=list(range(10));self.alloc=0
    @property
    def num_allocated_qubits(self):return 876+len(self.live)
    def alloc_qubits(self,n):
        assert n==1 and self.num_allocated_qubits<889
        self.live.append(max(self.live)+1)
        return [self.live[-1]]
    def alloc_bits(self,n):
        assert n==1 and not self.alloc
        self.alloc=1
        return [-1]
    def free(self,w):
        if w[0]==-1:self.alloc-=1
        else:self.live.remove(w[0])
    def cx(self,a,b):self.ops.append(('cx',a,b))
    def ccx(self,a,b,c):self.ops.append(('ccx',a,b,c))
    def hmr(self,q,m):assert m==[-1];self.ops.append(('hmr',q[0]))
    def push_condition(self,m):assert m==-1;self.enabled=True
    def pop_condition(self):self.enabled=False
    def cz(self,x,y):assert self.enabled;self.ops.append(('cz',x,y))
def main():
    rec=json.load(open('witness.json'))
    B=Trace()
    assert xor_dag(B,list(range(6)),list(range(6,10)),rec['gates'],rec['outputs'])==3
    assert B.alloc==0 and B.live==list(range(10))
    assert sum(o[0]=='ccx'for o in B.ops)==6
    f=wires.GF2Field(4)
    bad=0
    for src,d,mask in itertools.product(range(64),range(16),range(8)):
        expected=f.mul((0,1,6,7)[src&3],src>>2)
        r=src|(d<<6);ph=m=hits=0;badphase=0
        for op in B.ops:
            k=op[0]; a=r>>op[1]&1
            if k=='cx':r^=a<<op[2]
            elif k=='ccx':r^=(a&(r>>op[2]))<<op[3]
            elif k=='hmr':
                m=(mask>>hits)&1;hits+=1
                ph^=a&m;badphase^=a&m;r^=a<<op[1]
            elif k=='cz':ph^=m&a&(r>>op[2])
            else:raise AssertionError(op)
        assert hits==3 and ph==0 and r==(src|((expected^d)<<6))
        bad+=badphase
    assert bad>0
    result=dict(source_assignments=64,dirty_assignments=16,outcomes=8,cases=8192,
        phase_errors=0,value_errors=0,scratch_errors=0,negative_phase_errors=bad,CCX=6,helpers=3,classical_bits=1)
    print(result)
    Path('hmr_checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
