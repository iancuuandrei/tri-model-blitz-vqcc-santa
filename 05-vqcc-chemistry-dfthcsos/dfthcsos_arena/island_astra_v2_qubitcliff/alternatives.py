# SPDX-License-Identifier: Apache-2.0
"""Ablate geometry, LSB completions and direct, pair, four-way compilers."""
from pathlib import Path
import json
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree,breadth_first_order
from normalize import gauge,decode,one_error,one
from compact import unit,proj,blocks,err
from tenfit import SAMPLE
from bounds import CACHE
from pprm import Circuit,zeta,ones
from compiler import compile_batch,deltas
from audit import audit

def tree(u,w):
    g=(u@u.transpose(0,2,1))**2
    m=w@w.transpose(0,2,1)
    sensitivity=np.sqrt(np.maximum(np.sum((m@g)*m,axis=2),0)).ravel()
    v=np.abs(u.reshape(-1,76))
    affinity=(v.T*sensitivity)@v
    mst=minimum_spanning_tree(-affinity)
    order,parents=breadth_first_order(mst,0,directed=False)
    return np.array([(parents[i],i) for i in order[1:]],int)
def tree_test(ref):
    with np.load(SAMPLE) as f:
        u=unit(f['U'].astype(float));w=f['W'].astype(float)
        given=f['tree_edges']
    result={}
    for name,e in [('cluster_mst',tree(u,w)),('sample_balanced',given)]:
        z=gauge(u,e,10)
        ur,care,amp=decode(z,e,10,True)
        val=err(unit(ur).reshape(u.shape),w,ref['H2_mat'])
        result[name]=dict(error_2=val,free=int(np.sum(~care)),sum_J2=float(np.mean(np.sum(amp**2,axis=1))),edges=e.tolist())
        print(name,val,flush=True)
    return result
def correction(z,w,edges,x,ev):
    # For each quadruple, choose the cheapest row for parity enforcement.
    # This makes the lowest cross derivative vanish across consecutive batches.
    u,live,amp=decode(z,edges,10,True)
    y=w@x.reshape(len(w),w.shape[2],-1)
    sens=np.r_[abs(ev),np.linalg.norm(y,axis=2).ravel()]
    cost=(amp*sens[:,None]).reshape(-1,4,75)
    choice=np.argmin(cost,axis=1)
    source=z.reshape(-1,4,75)
    parity=np.bitwise_xor.reduce(source,axis=1)&1
    altered=source.copy()
    i,j=np.nonzero(parity)
    altered[i,choice[i,j],j]^=1
    diff=np.min(cost,axis=1)**2*parity
    return altered.reshape(z.shape),np.sum(diff,axis=0)
def lsb_test(ref,src):
    with np.load(src) as f:
        w=f['W'];o=f['H2_I']-w.sum(1);u=f['U'];z=f['angle_words'];e=f['tree_edges']
    x=blocks(proj(u),w)
    h=ref['h1_thc']-56.5*ref['S']+ref['beta_1']*np.eye(76)
    h1,ev,q=one(h,x,o)
    # Match the physical one-body ordering to the exact eigenvectors.
    from scipy.optimize import linear_sum_assignment
    _,indices=linear_sum_assignment(-abs(decode(z[:76],e,10)[0]@q.T))
    cand,cost=correction(z,w,e,x,ev[indices])
    result=[]
    for keep in [75,36,18,9,3]:
        z1=z.copy()
        z1[:,-keep:]=cand[:,-keep:]
        v=unit(decode(z1[76:],e,10)[0]).reshape(u.shape)
        xx=blocks(proj(v),w)
        d2=float(np.linalg.norm(xx.T@xx-ref['H2_mat']))
        h1,ev,q=one(h,xx,o)
        d1=one_error(z1[:76],e,10,h1,ev,q)
        log=dict(suffix=keep,changed=int(np.sum(z!=z1)),jacobian_proxy=float(cost[-keep:].sum()),error_1=d1,error_2=d2)
        print('soft',log,flush=True)
        result.append(log)
    return result

def unbranched(raw):
    c=Circuit(12,10,3,True)
    c.product_tree(zeta(raw),range(12),0)
    return c
def paired(raw):
    c=Circuit(12,10,3,True)
    a=raw[:2048];h=zeta([x^y for x,y in zip(a,raw[2048:])])
    h.extend([0]*(2048-len(h)))
    c.product_tree([x|(v<<30) for x,v in zip(zeta(a),h)],range(11),30)
    for k in range(30):
        c.add('CCX',11,c.temp+k,12+k)
        c.add('HMR',c.temp+k,write=k+1)
    c.phase(h,11)
    return c
def compiler_trials(src):
    z=np.load(src)['angle_words']
    row=next(deltas(z))
    stats=[]
    for name,method in [('direct_pprm',unbranched),('one_bit_fold',paired),('two_bit_prefix',lambda d:compile_batch(d)[0])]:
        obj=method(row)
        count=audit(obj.text,row,12,30)
        stats.append(dict(name=name,CCX=obj.cost['CCX'],Q=obj.qubits,checked_phase_coefficients=count))
    print(stats,flush=True)
    return stats
if __name__=='__main__':
    import sys
    src=sys.argv[1]
    with np.load(CACHE/'femoco_ref_cache.npz') as data:ref=dict(data)
    result={'input':src,'compiler_first_batch':compiler_trials(src),'tree':tree_test(ref),'soft_lsb':lsb_test(ref,src)}
    Path('alternatives.json').write_text(json.dumps(result,indent=2))
