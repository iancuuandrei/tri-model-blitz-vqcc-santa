# SPDX-License-Identifier: Apache-2.0
"""Sweep the paired three-check code. Fit the new transition while
preserving all later deltas bit for bit, including dead-branch values.
"""
from structured82 import *
from finalpass82 import fast
def run(m,ns):
    x=inputs();P=bank.output_basis(m,82);key=f'pair_{m}_12'
    order=np.array(json.loads(Path('results/'+key+'.json').read_text())['order'])
    q=x.q[order].copy();w=x.w.reshape(A-N,-1)[order[N:]-N].reshape(x.w.shape)
    H=weighted(x,.12)[order]
    cost=[bank.angle_costs(bank.signed(q[:,5*j:5*j+5]),H[:,5*j:5*j+5]) for j in range(15)]
    pair=np.load('tables/'+key+'.npz')['angle_words']
    q[:,65:]=pair[:,65:]
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:,np.arange(75)%5])
    for n in range(2,max(ns)+1):
        start=14-n;head=5*start;name=f'low{m}_{n:02d}'
        tail=q[:,head+5:].reshape(A,n,5)
        r=bank.extend_costs(q[:,head:head+5],tail,cost[start],cost[start+1:],P,12)
        assert np.array_equal(r['tail'][:,1:]^r['tail'][:,:-1],tail[:,1:]^tail[:,:-1])
        q[:,head:head+5]=r['prev'];q[:,head+5:]=r['tail'].reshape(A,-1)
        if n not in ns:continue
        print(name,'project',r['loss'],flush=True)
        a,b,o,fit=stable(x,q,w,x.o,head,its=90,alpha=.065,frac=.015,eta=2.2e-6,rounds=15)
        polish(x,a,b,o,m,12,n,key,name,9,.10)
        info=json.loads(Path('results/'+name+'.json').read_text())
        info.update(fit=fit,peak_all=check(),project_loss=r['loss'])
        save('results/'+name+'.json',info)
        fast(name)
if __name__=='__main__':run(int(sys.argv[1]),[int(i) for i in sys.argv[2:]])
