# SPDX-License-Identifier: Apache-2.0
"""Additional k=34,35 conditional and deterministic cases. Not an additional w_k^2 cohort."""
from interval import small,call,unpack
from dual import sha,base,np,C,vmul
from bridge import forward,backward,pack
from degree import family,prod
import json
def samples():
    rng=np.random.default_rng(350034)
    for k in (34,35):
        count=51200
        ret=np.zeros((count,70),dtype=np.uint16)
        x=ret[:,35-k:35];g=ret[:,70-k:]
        x[:]=np.stack([rng.choice(4095,size=k,replace=False)+1 for i in range(count)])
        x.sort(axis=1)
        g[:]=vmul(x,rng.integers(1,4096,size=x.shape,dtype=np.uint16))
        yield 'uniform_conditional_k'+str(k),ret
    for k in (34,35):
        _,x,g=family(k)
        arr=[]
        for scale,shift in ([(1,0),(2,0)] if k==34 else [(1,0),(1,1)]):
            y=prod(x,scale)^shift
            valid=(y!=0).all(axis=1)
            y=y[valid];ix=np.argsort(y,axis=1)
            for bit in range(12):
                ret=np.zeros((len(ix),70),dtype=np.uint16)
                ret[:,35-k:35]=np.take_along_axis(y,ix,axis=1)
                ret[:,70-k:]=np.take_along_axis(prod(g[valid],1<<bit),ix,axis=1)
                arr.append(ret)
        yield 'rank_families_k'+str(k),np.concatenate(arr)
def test(name,x):
    n=len(x)
    lib=C.CDLL(str(base/"tmp"/"interval.dll"))
    I,P=C.c_int,C.c_void_p
    lib.dual.argtypes=[I]+[P]*6;lib.peel.argtypes=[I,I,P,P,P];lib.insert.argtypes=[I,I,P,P]
    top=np.empty((n,7),dtype=np.uint16);nxt=np.empty((n,4),dtype=np.uint16)
    S=np.empty_like(x);z=np.empty_like(x);stats=np.zeros(20,np.int64)
    call(lib.dual,n,x,top,nxt,S,z,stats)
    goal=pack(z[:,66:])
    old,buf=pack(S[:,66:]),pack(top)
    f=[];b=[]
    a=forward(old,buf,n,f)
    assert a==goal and backward(a,buf,n,b)==old
    assert sum(o["T"] for o in f+b)==3754 and buf==pack(top)
    reg=S.copy();seq=np.zeros(4,np.int64);rev=np.zeros(4,np.int64)
    call(lib.peel,n,70,reg,np.zeros(n,dtype=np.uint16),seq)
    assert (seq[:3]==stats[:3]).all()
    assert (reg[:,:66]==z[:,:66]).all() and (reg[:,66:]==S[:,:4]).all()
    last=pack(reg[:,66:]^reg[:,:4])
    a,fa,q,_=small(last,n,False,840)
    assert a==goal
    v,fb,q1,_=small(a,n,True,840)
    assert v==last and q==q1==876
    reg[:,66:]=unpack(v,n)^reg[:,:4]
    call(lib.insert,n,70,reg,rev)
    assert np.array_equal(reg,S) and np.array_equal(rev[:3],seq[:3])
    return dict(name=name,rows=n,input_sha256=sha(x),out_sha256=sha(z),pairs0_1_2=stats[:3].tolist(),
         input_multiple_jump_count=int(stats[5]),max_input_jump=int(stats[6]),
         return_multiple_jump_count=int(stats[7]),max_return_jump=int(stats[8]),
         local_coefficient_tests=n*(fa["HMR"]+fb["HMR"]+sum(o["ops"]["HMR"] for o in f+b)),
         value_or_reset_errors=0,local_unpaid_HMR=0)
def main():
    rows=[]
    for name,x in samples():
        rows.append(test(name,x));print("VERIFIED",rows[-1],flush=True)
    s=dict(scope="conditional and fixed-class cases. Both gate endings around a CPU-only residual calculation. Not weighted official shots.",
           tested=rows,weighted_rows=0,conditional_rows=sum(z['rows'] for z in rows[:2]),
           rank_family_rows=sum(z['rows'] for z in rows[2:]),results_for_global_circuit=None)
    (base/"receipts"/"stress.json").write_text(json.dumps({"VERIFIED":s},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
