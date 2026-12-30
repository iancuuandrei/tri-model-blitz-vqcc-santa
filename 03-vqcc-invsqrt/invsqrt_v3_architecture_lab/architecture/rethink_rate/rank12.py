"""High-degree lower bound for isolated binary maps, restricted to reachable P.
Each polynomial of degree < d has zero ANF coefficients on masks of weight
>=d. Cancel every unobserved input symbolically before testing the rank.
"""
from bridge12 import state
from kernel import *

def insert(space,v):
    while v:
        k=v.bit_length()-1
        if k not in space:
            space[k]=v;return
        v^=space[k]

def high_rows(table,n,mind):
    m=(1<<n)
    weight=np.array([i.bit_count() for i in range(m)])
    active=np.flatnonzero(table>=0)
    missing=np.flatnonzero(table<0)
    values=np.where(table>=0,table,0)
    for i in range(n):
        tmp=values.reshape(-1,2,1<<i)
        tmp[:,1]^=tmp[:,0]
    # The coefficient at S takes XOR over all inputs T contained in S.
    # A missing input contributes an arbitrary OUTPUT VECTOR at T.
    unknown={};vectors=[]
    for mask in np.flatnonzero(weight>=mind)[np.argsort(-weight[weight>=mind],kind='stable')]:
        u=int.from_bytes(np.packbits((missing&mask)==missing,bitorder='little'),'little')
        val=int(values[mask])
        while u:
            r=u.bit_length()-1
            if r not in unknown:
                unknown[r]=(u,val);break
            w,x=unknown[r];u^=w;val^=x
        if not u and val:
            vectors.append((int(weight[mask]),val))
    return dict(observed=len(active),omitted=len(missing),vectors=vectors)

def prove():
    db=cache()
    p=np.unique(db['p'].astype(np.int64)^np.maximum(db['k'].astype(np.int64)-7,0))
    before,after,tag=state(p)
    n=17;dmin=14
    table=np.full(1<<19,-1,np.int64);table[p&524287]=(before&4095)|(tag<<12)
    sets=table.reshape(-1,1<<n)
    order=np.argsort(np.sum(sets<0,1))
    seen=[];blocks=[];progress=[]
    for index in order[:2]:
        data=high_rows(sets[index],n,dmin)
        blocks.append(dict(index=int(index),missing=data['omitted']))
        seen+=data['vectors']
    for name,bits in [('low',12),('low_with_carry',13)]:
        profile=[]
        for d in range(n,dmin-1,-1):
            space={}
            for degree,val in seen:
                if degree>=d:insert(space,val&((1<<bits)-1))
            r=len(space)
            profile.append(dict(d=d,rank=r,minimum=(r+d-2 if r else 0)))
        progress.append(dict(map=name,forward_lower_bound=max(z['minimum'] for z in profile),profile=profile))
    one=(np.ones_like(p),1)
    def bound(left,right):
        x=[one]+left;y=[one]+right
        return rank(x+y)-rank(x)
    reverse=bound([(before,20)],[(p,19)])
    reverse_joint=bound([(before,20),(tag,1)],[(p,19)])
    result=dict(active_P=len(p),dimension=n,blocks=blocks,bounds=progress,
                low_inverse_min=reverse,joint_inverse_min=reverse_joint)
    print(result,flush=True)
    save('rank12.json',result)
if __name__=='__main__':
    W[:]=np.load(HERE/'W12.npy');prove()

