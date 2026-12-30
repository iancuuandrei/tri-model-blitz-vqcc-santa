# SPDX-License-Identifier: Apache-2.0
"""All 33 S2 closing inputs from the fixed moments. Compare #76 and the
replacement in the same gate simulator without generating a file circuit."""
from narrow36 import *
import inspect
def footprint():
    record={}
    a=P.build_76_tables()
    def fn(moments):
        reason,D,N,p0,counters=P.run_76_batch(moments)
        eligible=np.array([not f for f in reason],dtype=bool)
        num=D.copy()
        den=N.copy()
        for k in range(33):
            node=a['slot_node'][k]
            t=a['t_of'][node];kap=a['kap'][node]
            def horner(q):
                lo,hi=0,0
                for coef in reversed(q):
                    lo,hi=P.kmul((lo,hi),(t,1))
                    lo^=coef
                return lo,hi
            dx=horner(den)
            nx=horner(num)
            val=P.kmul(nx,P.kinv0(dx))
            aa=P.kmul(dx,val)
            z=P.knorm(dx)
            bad=(aa[0]!=nx[0])|(aa[1]!=nx[1])
            # Nonzero remainder in a directed exception would require the CRT
            # code to interpolate. Do not silently drop such a row.
            if np.any(bad&eligible):
                print('residue violation',k,np.flatnonzero(bad&eligible)[:16],flush=True)
            assert not np.any(bad&eligible)
            record[k]=(z,val[0],val[1])
            q=num.copy();q[:-1]^=P.mul(den,val[0]^P.mul(t,val[1]));q[1:]^=P.mul(den,val[1])
            for j in range(len(q)-1,1,-1):
                q[j-1]^=q[j];q[j-2]^=P.mul(kap,q[j])
            assert not np.any(q[:2,eligible])
            num,den=den,q[2:]
        return reason,D,N,p0,counters
    return fn,record
def main():
    pl=read(ROOT/'receipts/delayed.json')['VERIFIED']['best']['plan']
    fn,r=footprint()
    fast='--fast' in sys.argv
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    batch=1024
    top=1024 if fast else 102400
    store=np.empty((33,3,top+678),dtype=np.uint16)
    n=0;ok={}
    for tag,a in [('weighted',tape[:top,:70]),('historical',tape[102400:102414,:70]),('directed',tape[102414:,:70])]:
        first=n
        for i in range(0,len(a),batch):
            r.clear()
            moments=a[i:i+batch].T.astype(np.int32)
            fail,D,N,p0,_=fn(moments)
            if i==0:
                chk=P.run_76_batch(moments)
                assert chk[0]==fail and np.array_equal(chk[1],D) and np.array_equal(chk[2],N)
            idx=[j for j,s in enumerate(fail) if not s]
            assert len(r)==33
            for k,(v,u,w) in r.items():
                store[k,:,n:n+len(idx)]=tower[np.array([v,u,w])[:,idx]]
            n+=len(idx)
        ok[tag]=n-first
        print('VERIFIED harvest',tag,ok[tag],flush=True)
    assert n==top+604 and ok['weighted']==top
    records=[]
    for i in range(33):
        x,u,v=store[i,:,:n]
        quarters=[u&63,u>>6,v&63,v>>6]
        # An input with zero denominator must also have zero head.
        orphan=int(((x==0)&((u|v)!=0)).sum())
        a=block(x,quarters,pl)
        ref=block(x,quarters,pl,True)
        assert a['output']==ref['output']
        assert a['peak']==ref['peak']==48 and ref['T']-a['T']==4
        records.append(dict(index=i,input_sha256=hashlib.sha256(store[i,:,:n].astype('<u2').tobytes()).hexdigest(),
                     output_sha256=a['output'],zero=a['zero'],orphan=orphan,
                     errors=a['errors'],T=a['T'],old=ref['T'],peak=a['peak'],paid=a['paid'],
                     additional_sign_checks=a['additional_sign_checks']))
        if i%4==0:print('VERIFIED slot',i,a['zero'],orphan,a['output'],flush=True)
    z=sum(s['zero'] for s in records);invalid=sum(s['orphan'] for s in records)
    print('VERIFIED ports',n*33,'den-zero',z,'invalid heads',invalid,flush=True)
    one=read(ROOT/'receipts/narrow.json')['VERIFIED']['port']
    if not fast:assert records[0]['output_sha256']==one['output']
    assert not invalid
    save('reverse',dict(accepted=ok,heads=n*33,slots=records,zero=z,invalid=invalid,
         phase_checks=sum(s['paid']+s['additional_sign_checks'] for s in records),local_static_saving=132),
         scope='Exact reverse extraction from the outgoing D and N forms, before ripple. All fixed S2 inverse cores. Each npclose slot on admitted rows, outside masks excluded from this local comparison. No decoded score or compiled saving.')
if __name__=='__main__':main()
