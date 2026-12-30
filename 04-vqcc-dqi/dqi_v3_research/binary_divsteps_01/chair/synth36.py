# SPDX-License-Identifier: Apache-2.0
"""All 33 S2 closing inputs from the fixed moments. Compare #76 and the
replacement in the same gate simulator without generating a file circuit."""
from narrow36 import *
import inspect
def footprint():
    helper=P.run_76_batch
    src=inspect.getsource(helper)
    key='        degD += 1'
    assert src.count(key)==1
    # After this step N_cur is the previous denominator.
    src=src.replace(key,key+"""
        sample_slot(s_idx,t_of[slot_node[s_idx]],N_cur[:degD],D_cur[:degD+1],c0,c1)
""")
    record={}
    def sample(k,t,oldD,newD,c0,c1):
        def at(a):
            p,h=0,0
            for v in reversed(a):
                p,h=P.kmul((p,h),(t,1))
                p=p^v
            return p,h
        den=at(oldD);num=at(newD)
        val=(c0^P.mul(t,c1),c1)
        reg=P.knorm(den)
        rec=P.kmul(den,val)
        assert all(np.array_equal(a,b) for a,b in zip(rec,num))
        assert np.array_equal(reg,P.mul(den[0],den[0]^den[1])^P.mul(2048,P.mul(den[1],den[1])))
        assert k not in record
        record[k]=(reg,val[0],val[1])
    ns=dict(vars(P),sample_slot=sample)
    exec(compile(src,'<R36 read-only observation of S2>', 'exec'),ns)
    return ns['run_76_batch'],record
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
    save('synthesis',dict(accepted=ok,heads=n*33,slots=records,zero=z,invalid=invalid,
         phase_checks=sum(s['paid']+s['additional_sign_checks'] for s in records),local_static_saving=132),
         scope='All fixed S2 inverse cores. Each npclose slot on admitted rows, outside masks excluded from this local comparison. No decoded score or compiled saving.')
if __name__=='__main__':main()
