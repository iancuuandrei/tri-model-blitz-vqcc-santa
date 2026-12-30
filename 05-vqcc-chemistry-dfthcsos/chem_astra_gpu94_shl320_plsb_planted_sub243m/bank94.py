# SPDX-License-Identifier: Apache-2.0
"""Curvature-optimal pure-high syndromes for the cold fixed continuous chart.
No chemical acceptance claim follows from the quadratic proxy."""
from recover94 import *
from locks94 import order,design
import ctypes as ct
from columns93 import pack as bits
from leaders import _span
import itertools,states
lib=ct.CDLL(str(HERE/'bank94.dll'))
lib.optimal94.argtypes=[ct.c_int]*3+[ct.c_void_p]*4
lib.optimal94.restype=None
def price(v,h,start,r,seed):
    rows=rref(design(r,seed))
    t=np.arange(32768,dtype='u4')
    a=sum(((t>>(3*j))&7)<<(6*j) for j in range(5))
    ids=sum((np.bitwise_count(a&u).astype('u2')&1)<<i for i,(p,u) in enumerate(rows)).astype('u2')
    assert set(np.bincount(ids).tolist())=={1<<(15-r)}
    out=np.zeros(((len(v)+15)//16,1<<r))
    v,h=np.ascontiguousarray(v,'f8'),np.ascontiguousarray(h,'f8')
    lib.optimal94(len(v),start,r,ids.ctypes.data,v.ctypes.data,h.ctypes.data,out.ctypes.data)
    return out,rows
def verify_one(v,h,start,checks,cost,s):
    fre=[j for j in range(30) if j%6<3 and j not in dict(checks)]
    tot=0.
    for a,b in zip(v,h):
        for k in range(start,15):
            best=np.inf
            for i in range(1<<len(fre)):
                p=sum((i>>j&1)<<l for j,l in enumerate(fre))
                for j,(l,m) in enumerate(checks):p|=(((s>>j)^(p&m).bit_count())&1)<<l
                d=sum(b[5*k+j]*min(((p>>(6*j)&7)+8*y-a[5*k+j])**2 for y in range(-4,4)) for j in range(5))
                best=min(best,d)
            tot+=best
    assert np.isclose(tot,cost,rtol=1.e-10,atol=1.e-19)
def ranks(s,r):
    h=[bits((s>>t)&1) for t in range(r)]
    base=[(1<<93)-1]+[bits((np.arange(93)>>i)&1) for i in range(7)]+[bits(g) for g in (planted_shift(1473)[::16,:5]>>6).T]
    rk=len(_span([v&((1<<92)-1) for v in base+h]))
    qr=len(_span(base+h+[v&w for v,w in itertools.combinations(base+h,2)]))
    return dict(rank_s=len(_span(h)),high_rank92=rk,quadratic_rank=qr)
def main():
    x=Raw();x.dual()
    f=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
    z=states.read(f);U,w,e=z['u'],z['w'],z['edges']
    e=e[order(U,w,e,12)]
    y=tensor(U,w);o=soften(x,y,x.offsets(y,w)[0],.145)
    ev,V=np.linalg.eigh(x.base-unpack(o.ravel()@y))
    order1=np.argsort(-abs(ev)); slots=np.argsort(np.arange(N)%16,kind='stable')
    r0=np.empty(N,int);r0[slots]=order1
    u=np.vstack((V.T[r0],U));ev=ev[r0]
    th,sg=chart(angles(u,e),e,0)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-(1-2*sg[:,None])*u))<1e-12
    center=th/STEP-planted_shift(1473).astype(float)
    # Diagonal Gauss-Newton responses for actual continuous rows, not their quantized copies.
    h=curvature(th/STEP,e,w,ev)
    rows=[]
    for r,seed in [(10,2041),(12,2145),(14,2145)]:
        for start in [2,0]:
            price_all,checks=price(center,h,start,r,seed)
            chosen=price_all.argmin(1)
            rec=ranks(chosen,r)
            assert rec['rank_s']==r and rec['high_rank92']==13+r and rec['quadratic_rank']==93
            for b in (4,92):
                pos=slice(16*b,16*b+16)
                verify_one(center[pos],h[pos],start,checks,price_all[b,chosen[b]],int(chosen[b]))
            count=int(np.sum((price_all==price_all.min(1,keepdims=True)).sum(1)>1))
            print(r,start,rec,count,flush=True)
            rows.append(dict(**rec,seed=seed,head=start,followers=14-start,r=r,checks=checks,
                bank_ids=chosen.tolist(),candidates_per_bank=2**r,banks_with_ties=count,minimum_quadratic=float(price_all.min(1).sum()),
                enumerated=93*2**r,verified_banks=[4,92],unique_minimizers=int(93-count)))
    savejson(HERE/'bank_optima.json',dict(probe_hash=digest(f/'state.json'),rows=rows,process=cpu_info()))
if __name__=='__main__':main()

