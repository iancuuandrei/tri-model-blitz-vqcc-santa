# SPDX-License-Identifier: Apache-2.0
"""Replay #82's frozen order schedule on m=22 and m=18, absent from its sweep."""
from run85 import *
def frozen(m):
    x=load(42);n=2;L=12
    key=f'ref_pair_{m}_12'
    name=f'F_42_2_{m}_12'
    if Path('tables/'+name+'.npz').exists():return 'tables/'+name+'.npz'
    P=bank.output_basis(m,82)
    take=np.asarray(json.loads(Path('results/'+key+'.json').read_text())['order'])
    q,w=om.carry(x.q,x.e,x.w,GA,take)
    H=weighted(x,.12)[take]
    cost=[bank.angle_costs(bank.signed(q[:,j:j+5]),H[:,j:j+5]) for j in (60,65,70)]
    pair=np.load('tables/'+key+'.npz')['angle_words']
    tail=pair[:,65:].reshape(A,2,5)
    delta=tail[:,1]^tail[:,0]
    sol=bank.extend_costs(q[:,60:65],tail,cost[0],cost[1:],P,L)
    q[:,60:65]=sol['prev'];q[:,65:]=sol['tail'].reshape(A,-1)
    assert np.array_equal(q[:,65:70]^q[:,70:],delta)
    meta=dict(m=m,L=L,n=n,c=42,rankseed=82,mode='F',order=key,H_after=sol['loss'],
              frozen_delta=hasharr(delta),source=sha('tables/'+key+'.npz'))
    finish(x,q,w,x.o,meta,name)
    path='tables/'+name+'.npz'
    new=np.load(path)['angle_words']
    assert np.array_equal(new[:,65:70]^new[:,70:],delta)
    return path
if __name__=='__main__':
    readback([frozen(m) for m in (22,18)])
    check()
