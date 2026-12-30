# SPDX-License-Identifier: Apache-2.0
"""m=6 front with clean interface. Reconstruct three residues and the high
scale at different adjoint boundaries, leaving six clean wires after P.
"""
from short_front import *
from centre_bound import bits,combinations
from logic import factors,plain
from class_opt import one_product
from prefix import solve
from scale import and3,unand3
def high_scale():
    db=front(0)[:255]; k=db['k'].astype(np.int64)
    cols=[(w>>b)&1 for w,n in [(db['p'].astype(np.int64),20),(db['q'].astype(np.int64),6)]for b in range(n)]
    terms=[()]+[(i,)for i in range(len(cols))]+list(combinations(range(len(cols)),2))
    arr=[(1<<len(k))-1]+[bits(x)for x in cols]+[bits(cols[i]&cols[j])for i,j in combinations(range(len(cols)),2)]
    mask=solve(arr,bits(k>=8))
    assert mask is not None
    hi=[term for i,term in enumerate(terms)if mask>>i&1]
    lo=one_product([x[:63]for x in cols],(k[:63]==9).astype(int))[1]
    return hi,lo

def clean(use_u5=False):
    c,p,(r,)=build_front(True,use_u5)
    v=list(range(16,22));flags=list(range(22,25));a,b,l=flags;h=25
    c.tag('D2_LOW')
    # The fractional residue is a quadratic polynomial of v and P.
    # It does not involve P0 or P1, so the scale code is immaterial.
    start=len(c.ops);debt=c.hmr(r)
    def rem():
        c.xor(r,core.ONE,v[5],p[6],p[7])
        for i in range(4):
            c.cx(p[6-i],p[5-i]);c.ccx(v[i],p[5-i],r);c.cx(p[6-i],p[5-i])
        c.ccx(v[4],p[2],r);c.z(r,debt)
    c.install(start,rem)
    c.free_([r])
    c.tag('SCALE')
    hi,lo=high_scale()
    start=len(c.ops)
    t=c.and_compute(h,a)
    c.xor(p[0],h,t);c.cx(t,p[1])
    c.xor(a,h,t);c.cx(h,b);c.cx(h,l)
    mt=c.hmr(t);mh=c.hmr(h)
    def recover():
        def project(form):
            z=c.alloc()[0];plain(c,z,p+v,form);return z
        def drop(z,form):
            m=c.hmr(z);c.free_([z]);plain(c,None,p+v,form,phase=m)
        e=and3(c,flags)
        z=project(hi);c.ccx(e,z,h);drop(z,hi)
        unand3(c,flags,e)
        z=project(lo);c.ccx(h,z,t);drop(z,lo)
        c.z(h,mh);c.z(t,mt)
        c.xor(a,h,t);c.cx(h,b);c.cx(h,l)
        c.xor(p[0],h,t);c.cx(t,p[1])
        c.and_erase(h,a,t,free=False)
    c.install(start,recover)
    c.free_([t,h])
    assert len(c.free)==6 and set(c.free).isdisjoint(p+v+flags)
    return c,p,v,flags
def verify(quick=False,use_u5=False):
    c,p,v,k=clean(use_u5)
    rev=c.rev(c.ops);db=front(0)
    print(c.summary(),c.free,flush=True)
    tested=0
    for sl in batches(65536 if quick else N):
        x=np.arange(sl.start+1,sl.stop+1,dtype=np.int64)
        s=core.K.Sim(len(x),35,seed=sl.start+8561)
        s.set_word(range(22),x);initial=s.q.copy();s.run(c.ops)
        assert np.array_equal(s.get_word(p,True),db[sl]['p'])
        assert np.array_equal(s.get_word(v),db[sl]['q']-64)
        assert np.array_equal(s.get_word(k),np.minimum(7,db[sl]['k']))
        assert not s.q[c.free].any()
        s.run(rev)
        assert np.array_equal(s.q,initial)
        actual=s.ang+(s.sign.astype(np.uint64)<<63)
        expect=(offset(x)+(((16<=x)&(x<=63))|(x<=7)).astype(np.int64)).astype(np.uint64)<<61
        ix=np.flatnonzero(actual!=expect)[:8]
        if len(ix):raise ValueError((x[ix],actual[ix]>>61,expect[ix]>>61))
        tested+=len(x)
    audit=dict(N=tested,peak=c.peak,P=p,v=v,k=k,free=c.free,stages=c.summary(),
        split_op=len(core.K.kmx_text(c,list(range(22))).splitlines())-23,
        products=c.toffolis_exp()+c.toffolis_exp(rev))
    print(audit,flush=True)
    if quick:return
    c.ops.extend(rev)
    path=HERE/('m6_0/u5_front.kmx' if use_u5 else 'm6_0/clean_front.kmx')
    path.write_bytes(core.K.kmx_text(c,list(range(22))).encode())
    audit.update(kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),gate_audit=count(path))
    assert audit['products']==audit['gate_audit']['expected']
    save('m6_0/u5_front.json' if use_u5 else 'm6_0/clean_front.json',audit)
if __name__=='__main__':verify('--quick' in sys.argv,'--u5' in sys.argv)
