"""Close the 36-wire circuit using only gate-emitted components.
The exact simulator of each tree computes its reversible permutation for
all control assignments. Here these compiled permutations accelerate the
full x loop. The arithmetic head and exterior use K.Sim instructions.
"""
from data import *
from lead_pair import measured
from anchor import Direct,run_anchor
from joint_check import join
from shell_gate import exterior,C
import csv

def ledger(name='audit.csv'):
    with (HERE/name).open() as f:
        return {(r['type'],int(r['j'])):{k:int(v) for k,v in r.items() if k!='type'} for r in csv.DictReader(f)}

def stats():
    a=ledger()
    ar=read(HERE/'leading.json')
    parts=[]
    for j in range(15,0,-2):
        def count(t,i,book=a):
            s=book[t,i]
            return s['forward']+s['reverse']
        root=a['pair',j]
        fwd,rev=root['forward'],root['reverse']
        joint=count('pair',j)
        single=count('solo',j)+count('solo',j-1)
        if j==15:fwd,rev=ar['joint']['forward'],ar['joint']['reverse']
        with (HERE/f'pair{j:02}.csv').open() as meta:
            early=2*min(int(r['fixed_schedule']) for r in csv.DictReader(meta))
        parts.append(dict(high=j,low=j-1,early_tree=early,
                         tree=joint,separate_tree=single,chosen=fwd+rev,forward=fwd,reverse=rev,
                         peak=root['peak'],separate=single if j!=15 else ar['separate']['total']))
    sums={k:sum(r[k] for r in parts) for k in ('early_tree','tree','separate_tree','chosen','forward','reverse','separate')}
    ext=read(GRID/'tables.json')
    total=sums['chosen']+ext['cost']
    score=36*(total+ext['angles'])
    doc=dict(parts=parts,sums=sums,peak=36,gate_exterior=ext['cost'],phase=ext['angles'],
            limit=ext['limit'],equivalents=total,score=score,
            solo_score=36*(sums['separate']+ext['cost']+ext['angles']),
            saved=sums['separate']-sums['chosen'],saving_fraction=1-sums['chosen']/sums['separate'])
    save('cost.json',doc)
    print(sums,'score',score,flush=True)
    return doc

class Circuit(Direct):
    def __init__(self):
        super().__init__()
        c,_,_,_=exterior(2,2,True,True)
        a=measured(True,False);b=measured(True,True)
        self.head=list(join(a.ops,c.nbits));self.undo=list(join(b.ops,c.nbits+a.nbits))
        self.f=a.toffolis_exp();self.b=b.toffolis_exp()
        self.tab={}
        for j in range(13,0,-2):
            forward=np.fromfile(HERE/f'pair{j:02}.map',np.uint8)
            assert len(forward)==1<<22
            # Reconstruct the inverse on all 256 possible packed byte
            # values, accepting only actual permutations.
            import itertools
            inv=np.zeros(256,np.uint8)
            good=np.zeros(256,bool)
            for p in itertools.permutations(range(4)):
                idx=sum(v<<(2*k) for k,v in enumerate(p));good[idx]=1
                inv[idx]=sum(k<<(2*v) for k,v in enumerate(p))
            assert good[forward].all()
            self.tab[j]=forward,inv[forward]
    def apply(self,sim,d,order):
        fw=order.start==15
        if fw:sim.run(self.head)
        for j in (range(13,0,-2) if fw else range(1,14,2)):
            w=sim.get_word(self.work)
            key=(((d-257)>>1)<<15)|((w>>(j+1))<<(j-1))|(w&((1<<(j-1))-1))
            old=(w>>(j-1))&3
            new=(self.tab[j][int(not fw)][key]>>(2*old))&3
            sim.set_word(self.work[j-1:j+1],new)
        if not fw:sim.run(self.undo)

def validate(last=N):
    controller=Circuit()
    doc=run_anchor(last,direct=True,controller=controller)
    doc.update(grid='Gate-level head and seven exhaustively simulated gate permutations',
        gate_maps={str(j):sha(HERE/f'pair{j:02}.map') for j in range(13,0,-2)})
    doc['cost_exterior']=doc.pop('cost');doc.pop('remaining')
    doc['cost']=stats()
    if last==N:save('domain.json',doc)
    print(last,doc['max_ratio'],doc['min_slack'],flush=True)
if __name__=='__main__':
    if '--cost' in sys.argv:stats()
    else:validate(8192 if '--quick' in sys.argv else N)
