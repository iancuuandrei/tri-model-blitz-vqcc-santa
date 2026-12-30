# SPDX-License-Identifier: Apache-2.0
"""Recover short exact integer relations for high phase positions using a
nonsingular binary minor. Greedy choice starts at the common scale."""
from round_all import *
def cofactor(A,j):
    b=[int(i==j) for i in range(A.shape[1])]
    v=exact(A.T,b)
    mult=lcm(*(x.denominator for x in v))
    return [int(x*mult) for x in v]
def basis(db,seed):
    rng=np.random.default_rng(seed)
    ids=[]
    for k in range(8):
        low=1<<(20-2*k);high=min(4*low,N+1)
        ids.extend((rng.integers(low,high,size=(240 if k==0 else 20))-1).tolist())
    ids=np.array(ids)
    obs,err=columns(db[ids],0)
    other,_=columns(db[ids],1)
    rank={};chosen=[]
    for i,x in enumerate(obs):
        if x!=other[i]:continue
        row=(int(x)&((1<<33)-1))|(1<<33)
        while row:
            pos=row.bit_length()-1
            if pos not in rank:
                rank[pos]=row;chosen.append(i);break
            row^=rank[pos]
        if len(chosen)==34:break
    if len(chosen)<34:return
    return ids[chosen],features(obs[chosen],None)
def complete():
    data=json.loads((HERE/'deletions.json').read_text())
    rows=data['cases']
    db=cache()
    seek=set(range(33))-{v['drop']for v in rows}
    for seed in range(130):
        if not seek:break
        pair=basis(db,seed)
        if pair is None:continue
        ix,A=pair
        for j in sorted(seek):
            r=cofactor(A,j)
            den=sum(map(abs,r))
            residue=sum(int(v)*int(t)for v,t in zip(r,db['ref'][ix]))
            distance=abs((residue+(1<<60))%(1<<61)-(1<<60))
            lim=sum(int(t)*abs(v)for t,v in zip(db['tol'][ix],r))-distance
            if lim>=0:continue
            doc=dict(drop=j,x=[int(x+1) for x,y in zip(ix,r)if y],
                     signed_weights=[y for y in r if y],numerator=lim,denominator=den,period=1<<61)
            doc['upper_margin']=verify(doc)
            print(seed,j,len(doc['x']),doc['upper_margin'],flush=True)
            rows.append(doc);seek.remove(j)
    data['covered']=len(rows);data['distinct_inputs']=len({i for r in rows+[data['ceiling']] for i in r['x']})
    data['cases']=sorted(rows,key=lambda r:r['drop'])
    save('phase_certificate.json',data)
    print('missing',seek,'distinct inputs',data['distinct_inputs'],flush=True)
if __name__=='__main__':complete()
