# SPDX-License-Identifier: Apache-2.0
"""m=6, Q35. Signed 21-bit U, 23-bit remainder, 6 v and 3 k wires.
A true gate-level header + division + tail + adjoint with no supplied
digit inputs. Export a block, not a phase oracle or a submission.
"""
from short_body import *
from head import init
from reduced import rotate,SPEC
from program import via,program

def header(c,r,v,src):
    c.tag('INITIAL')
    init(c,v,r[1:])
    c.flip(r[14:22])
    def frame(func):
        # Complementing the top bit both before and after the add cancels.
        # It stays in the true remainder frame throughout the computation.
        pivot=r[14]
        for x in r[15:22]:c.cx(pivot,x)
        func(pivot)
        for x in r[15:22]:c.cx(pivot,x)
    for t in (17,16,15,14):
        c.tag('HEADER'+str(t))
        g=SPEC[t-1]
        frame(lambda a:rotate(c,v[7-g[1]:]+[r[22]],a,g))
        core.plus(c,src,r[t:])
    c.tag('UNFRAME')
    c.x(r[22])
    frame(lambda a:via(c,v[::-1]+[r[22]],a,program('w22'),r[:3],initial_zero=False))
    c.x(r[22])

def run(j):
    cfg=json.loads((HERE/('body_select%d.json'%j)).read_text())
    c=emitter(cfg['cnot'],header)
    cost=price(c);print(cost,flush=True)
    assert c.peak==35
    boundary=next(i for i,tag,n in c.tags if tag=='BM')
    rev=c.rev(c.ops)
    db=front(j);ref=cache();t,q,c3=formula(j)
    f=((q+np.minimum(c3,60)+1)&~1)+(t&1)
    assert all_pairs(f)==0
    fit=cfg['phase_fit']
    assert fit['bias']==fit['mask']==0
    margin=1<<62;tested=0;top=set();conf=np.zeros(128,np.uint8)
    ratio=0.;umin=1<<62;umax=-umin
    for sl in batches():
        d0=db[sl];p=d0['p'].astype(np.int64)
        q=d0['q'].astype(np.int64);v=q-64;d=2*q+1
        k=d0['k'].astype(np.int64)
        u=2*p+f[(p>>6)+8192]
        umin=min(umin,int(u.min()));umax=max(umax,int(u.max()))
        h=((1<<27)+u)//(d<<15)
        r=(1<<27)+u-((2*h+1)*d<<14)
        assert np.all((-1<<22)<=r) and np.all(r<(1<<22))
        s=core.K.Sim(len(p),35,seed=sl.start+401+j)
        s.set_word(range(21),u);s.set_word(range(23,29),v)
        s.set_word(range(29,32),np.minimum(k,7))
        start=s.q.copy();s.run(c.ops,stop=boundary)
        observed=s.get_word(range(23),True)
        if not np.array_equal(observed,r):
            ii=np.flatnonzero(observed!=r)[:5]
            raise ValueError([ii+sl.start+1,u[ii],v[ii],h[ii],r[ii],observed[ii]])
        assert not s.q[32:].any()
        s.run(c.ops,start=boundary)
        assert not s.q[32:].any() and np.array_equal(start[23:32],s.q[23:32])
        code=s.get_word(range(2,23))^((1<<21)-1)
        ell=code>>20
        recovered=((1<<14)+d*(1-2*ell))//(4*d)
        assert np.array_equal(recovered,h)
        top.update(np.unique(h).tolist())
        np.bitwise_or.at(conf,v,1<<(h&1).astype(np.uint8))
        y=(recovered<<21)|code
        # Independent check of the CNOT repair and signed numeric tail.
        keys,A=inputs(d0,u&~1)
        selected=[keys.index(tuple(b))for b in cfg['cnot']]
        actual=u^np.bitwise_xor.reduce(A[:,selected],1)
        answer,residue=E.main_m(q,actual,6)
        assert np.array_equal(y,answer)
        assert np.array_equal(s.get_word([0,1]),residue&3)
        w=T.obs_standard(y,k)
        err=((w.astype(np.uint64)<<28)-ref[sl]['ref']).view(np.int64)+apply(w,fit['delta'])
        tol=ref[sl]['tol']
        margin=min(margin,int(np.min(tol-np.abs(err))))
        ratio=max(ratio,float(np.max(np.abs(err)/tol)))
        s.run(rev)
        assert not s.ang.any() and not s.sign.any() and np.array_equal(start,s.q)
        tested+=len(k)
    assert margin>0 and tested==N and umin>=-(1<<20) and umax<(1<<20)
    assert top==set(range(16,32))
    head=sum(a+b for n,_,_,a,b in cost['stages']if n not in ['BM','BM_TAIL'])
    folder=HERE/('m6_%d'%j);folder.mkdir(exist_ok=True)
    c.ops=c.ops+rev
    kmx=core.K.kmx_text(c,list(range(21))+list(range(23,32)))
    path=folder/'main_roundtrip.kmx'
    path.write_bytes(kmx.encode())
    doc=dict(variant=SPECS[j]['name'],checked=tested,peak=c.peak,price=cost,header=head,
      cnot_count=sum(key!='const' for key,b in cfg['cnot']),x_count=sum(key=='const' for key,b in cfg['cnot']),
      restored=True,margin=margin,phase=objective(margin),max_ratio=ratio,bias=0,
      h_values=sorted(top),v_only_ambiguous=int((conf==3).sum()),v_plus_high_bit_ambiguous=0,
      u_range=[umin,umax],grid_duplicates=0,actual_kmb=False,cubic_positive_cap=60,
      kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
      arithmetic_left_at_35=58000/35-objective(margin)-cost['products'],
      scope='Numerical words before MAIN. Gate-level header, BM, BM_TAIL and reverse with one sampled HMR trajectory per x. Numerical decoding and phase after MAIN.')
    print(doc,flush=True);save('m6_%d/result.json'%j,doc)
if __name__=='__main__':
    for j in (0,1):run(j)
