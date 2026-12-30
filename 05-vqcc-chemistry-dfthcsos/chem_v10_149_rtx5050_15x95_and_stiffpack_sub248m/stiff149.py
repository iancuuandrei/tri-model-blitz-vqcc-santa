# SPDX-License-Identifier: Apache-2.0
"""Sensitivity of the 75 angles and two lawful re-encodings, checked in original vector space."""
from receipt92 import *
from geometry import row_mass,splitmass,sample_price,angles,STEP
from orientation import frame,planted_shift
import heapq
def order(e,cost):
    latest={};parents=[]
    for j,edge in enumerate(e):
        parents.append({latest[k] for k in edge if k in latest})
        for i in edge:latest[i]=j
    leaders={0,1,2,3,6,9,11,13}
    result=[]
    for i in range(len(e)):
        ready=[j for j in range(len(e)) if j not in result and parents[j]<=set(result)]
        result.append((max if i//5 in leaders else min)(ready,key=lambda j:cost[j]))
    assert np.array_equal(splitmass(e)[result],splitmass(e[result]))
    return np.array(result)
def rooted(weights):
    # Huffman merging minimizes the sum of weighted depths. Reverse the merges
    # to order rotations by non-increasing exact incoming weighted mass.
    h=[(float(x),i) for i,x in enumerate(weights)]
    heapq.heapify(h);edges=[]
    while len(h)>1:
        a,x=heapq.heappop(h);b,y=heapq.heappop(h)
        x,y=sorted((x,y));edges.append([x,y]);heapq.heappush(h,(a+b,x))
    assert h[0][1]==0
    return np.array(edges[::-1],dtype=np.int64)
def run(s):
    src=HERE.parent/'chem_v10_a100_overnight/job04c_winners'/s
    z=dict(np.load(src/'candidate.npz'))
    q,e,w=z['angle_words'],z['tree_edges'],z['W']
    assert np.array_equal(e,np.load(src/'tree.npy'))
    U=decode(q,e)
    v=U[76:]
    wei=row_mass(v,w)
    a=wei@(v**2)
    costs=splitmass(e)@a
    idx=order(e,costs)
    u=decode(q[:,idx],e[idx])
    assert np.array_equal(U,u)
    dest=HERE/'bases'/s
    np.savez(dest/'commute.npz',**dict(z,angle_words=q[:,idx],tree_edges=e[idx]))
    Y=frame(q[:,idx],e[idx],planted_shift(len(q)))[0]
    np.savez(dest/'planted.npz',**dict(z,angle_words=Y,tree_edges=e[idx],U=decode(Y[76:],e[idx]).reshape(z['U'].shape)))
    new=rooted(a)
    sorted_mass=splitmass(new)@a
    assert np.max(np.diff(sorted_mass))<1e-12
    theta=angles(U,new)
    rec=dm.reconstruct_u_vectors(theta/np.pi,new)
    dev=np.max(abs(rec-U));assert dev<2e-13
    out=np.rint(theta/STEP).astype('i8')%128
    np.savez(dest/'sorted_round.npz',**dict(z,angle_words=out.astype('u1'),tree_edges=new,U=decode(out[76:],new).reshape(z['U'].shape)))
    np.savez('forge/inputs/'+s+'.npz',U=v.reshape(z['U'].shape),W=w,H2_I=z['H2_I']-w.sum(1),tree_edges=new)
    rows=dict(shape=s,src=digest(src/'candidate.npz'),tree=digest(src/'tree.npy'),commuting_order=idx.tolist(),exact_vector_delta=np.max(abs(u-U)),full_continuous_delta=dev,ordered_mass=sorted_mass.tolist(),mass_original=costs.reshape(15,5).sum(1).tolist(),mass_commuting=costs[idx].reshape(15,5).sum(1).tolist(),peak=peak_rss())
    savejson(HERE/'receipts'/(s+'.trees.json'),rows)
    print(s,rows['exact_vector_delta'],dev,peak_rss())
if __name__=='__main__':
    for s in ['11_127_35','11_127_37']:run(s)


