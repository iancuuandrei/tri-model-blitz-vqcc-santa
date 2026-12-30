# SPDX-License-Identifier: Apache-2.0
"""A complete backend from the parity-encoded U, v and saturated k.
Ordinary 25-bit router, no arbitrary global bias or external high digits.
The k=9 quarter turn is included here. Only the x=1..3 eighth-turn offsets
are attributed to the front end as in the full control.
"""
from short_main import *
import endpoint,short_router
from logic import factors,plain,evaluate
from scale import and3,unand3
from prefix import solve
from class_opt import one_product
from centre_bound import bits,combinations

def prefix(c,r,v,src):
    # A true 24-bit projection outbound, 23-bit projection on the return.
    # This exports w22 directly. Reverse arithmetic retires its HMR debt.
    from formulae import frame16,frame15,frame14
    tables={17:frame16,16:frame15,15:frame14}
    z=c.alloc()[0];assert z==32
    reg=r+[z];debts={}
    c.owed={15:c.bit(),14:c.bit()};c.top_measure=c.bit();c.join_sign=c.bit()
    c.tag('HEAD')
    i=len(c.ops)
    init(c,v,reg[1:])
    def frame(p,ins,flip=False):
        a=r[15]
        for x in r[16:]:c.cx(a,x)
        if flip:c.x(a)
        via(c,ins,a,p,r[:3],initial_zero=False)
        for x in r[16:]:c.cx(a,x)
    for t in (17,16,15):
        frame(tables[t],v[::-1][:4]+[z],t==17)
        debts[t]=core.NW.fwd(c,src,reg[t:],None)
    c.x(z);frame(program('w23'),v[::-1][:5]+[z]);c.x(z)
    for x in r[14:]:c.xor(x,core.ONE,z)
    debts[14]=core.NW.fwd(c,src,r[14:],None)
    for x in r[14:]:c.xor(x,core.ONE,z)
    def reverse():
        c.free_([z])
        pivot=r[14]
        def side():
            for x in r[15:22]:c.cx(pivot,x)
            c.z(pivot,c.top_measure)
            for x in (v[2],v[3],r[22]):c.cz(pivot,x,c.join_sign)
        side()
        c.x(r[22]);via(c,v[::-1]+[r[22]],pivot,program('w22'),r[:3],initial_zero=False);c.x(r[22])
        side()
        for t in range(14,18):
            tgt=r[t:];debt=debts[t]
            c.flip(tgt)
            core.NW.game_add(c,src,tgt,None,debt,3,last_debt=debt.get(len(tgt)-1))
            c.flip(tgt)
            def cofactor():
                for x in r[15:22]:c.cx(pivot,x)
                for b,m in c.owed.items():
                    if t>=b+1:c.z(pivot,m)
            cofactor();g=SPEC[t-1]
            rotate(c,v[7-g[1]:]+[r[22]],pivot,g)
            if t==17:c.x(pivot)
            cofactor()
        q0=len(c.ops);init(c,v,r[1:])
        restore=c.rev(c.ops[q0:]);del c.ops[q0:];c.ops.extend(restore)
        c.reclaim([z])
    c.install(i,reverse)
    c.extra.append(z)

def data(cfg,sl):
    j=cfg['j']
    db=front(j)[sl];t,q,c3=formula(j)
    f=((q+np.minimum(c3,60)+1)&~1)+(t&1)
    p=db['p'].astype(np.int64)
    k=db['k'].astype(np.int64);v=db['q'].astype(np.int64)-64
    u=2*p+f[(p>>6)+8192]
    keys,A=inputs(db,u&~1)
    actual=u^np.bitwise_xor.reduce(A[:,[keys.index(tuple(b))for b in cfg['cnot']]],1)
    y,r=E.main_m(64+v,actual,6)
    return u,v,k,y,r

def classifiers(cfg):
    u,v,k,y,r=data(cfg,slice(0,255))
    assert np.min(k)==7
    cols=[(w>>b)&1 for w,n in [(y,25),(v,2),(r,2)]for b in range(n)]
    entry=json.loads((HERE/('m6_%d'%cfg['j'])/'classifier.json').read_text())
    best=[tuple(z) for z in entry['terms']]
    assert len(factors(best)[1])==entry['rank']==9
    from scale import projection
    assert np.array_equal(projection(cols, [[],best]),k>=8)
    q9=one_product([x[:63]for x in cols],(k[:63]==8).astype(int))[1]
    return best,q9

def expand(c,F,signals,hi,lo,high_t):
    a,b,l=F
    e=and3(c,F)
    def projection(terms):
        t=c.alloc()[0];plain(c,t,signals,terms);return t
    def drop(t,terms):
        m=c.hmr(t);c.free_([t]);plain(c,None,signals,terms,phase=m)
    t=projection(hi)
    g=c.and_compute(t,e)
    drop(t,hi);unand3(c,F,e)
    def low():
        t=projection(lo)
        c.ccx(g,t,a)
        drop(t,lo)
    c.cx(g,l);c.cx(g,b);low()
    def close(k9):
        # The high (33rd) phase digit is 1 on k=8, and Y24 on k=9.
        if high_t:
            top=c.and_compute(k9,signals[24])
            c.xor(top,g,k9)
            c.zp(top,1<<61)
            c.xor(top,g,k9)
            c.and_erase(k9,signals[24],top)
        c.zp(k9,1<<62)
        c.and_erase(g,a,k9)
        low();c.cx(g,b);c.cx(g,l)
        m=c.hmr(g);c.free_([g])
        e=and3(c,F)
        lin,pairs=factors(hi)
        for i in lin:
            if i<0:c.z(e,m)
            else:c.cz(e,signals[i],m)
        for L,R in pairs:evaluate(c,signals,L,R,lambda x,y:c.ccz(e,x,y,cond=m))
        unand3(c,F,e)
    return F+[g],close

def make(cfg,high_t=True):
    hi,lo=classifiers(cfg)
    print('classifier ranks',len(factors(hi)[1]),len(factors(lo)[1]),flush=True)
    c=emitter(cfg['cnot'],prefix)
    v=list(range(23,29));F=list(range(29,32));reg=list(range(23))+[32]
    undo=c.rev(c.ops);parts=c.summary()
    c.extra=[]
    c.tag('END')
    ledger={}
    def mark(key):
        nonlocal t
        ledger[key]=c.toffolis_exp(c.ops[t:])
        t=len(c.ops)
    t=len(c.ops)
    angles=[(1<<(28+i))+x for i,x in enumerate(cfg['phase_fit']['delta'])]
    c.xor(2,core.ONE,*F[:2]);c.zp(2,angles[0]);c.xor(2,core.ONE,*F[:2])
    word,restore=endpoint.recode(c,[None]+v,reg)
    mark('digits')
    flags,close=expand(c,F,word+v[:2]+reg[:2],hi,lo,high_t)
    mark('unscale')
    coeff=dict(mask=[False]*33,angles=angles,add_t=False,one_direct_t=True)
    k9=short_router.route(c,flags,word,coeff)
    mark('router')
    close(k9);mark('close')
    restore();mark('restore')
    c.ops.extend(undo)
    return c,dict(stages=parts,endpoint=ledger,arithmetic=c.toffolis_exp(),peak=c.peak)

def run(j,quick=False):
    cfg=json.loads((HERE/('body_select%d.json'%j)).read_text())
    c,doc=make(cfg)
    print(doc,flush=True)
    fit=cfg['phase_fit']
    assert fit['bias']==fit['mask']==0
    ref=cache();margin=1<<62;tested=0;worst=0;ratio=0.
    for sl in batches(65536 if quick else N):
        u,v,k,y,r=data(cfg,sl)
        s=core.K.Sim(len(u),35,seed=182+sl.start+j)
        s.set_word(range(21),u);s.set_word(range(23,29),v)
        s.set_word(range(29,32),np.minimum(k,7))
        start=s.q.copy()
        s.run(c.ops)
        w=T.obs_standard(y,k)
        expected=(w.astype(np.uint64)<<28)+apply(w,fit['delta']).astype(np.uint64)
        actual=s.ang+(s.sign.astype(np.uint64)<<63)
        diff=(actual-expected).view(np.int64)
        if np.any(start!=s.q) or np.any(diff):
            print('reg',np.flatnonzero(np.any(start!=s.q,1)),flush=True)
            a=np.flatnonzero(diff)[:12]
            raise ValueError([int(np.sum(diff!=0)),a+1+sl.start,k[a],diff[a]])
        err=(actual-ref[sl]['ref']).view(np.int64)
        tol=ref[sl]['tol']
        slk=tol-np.abs(err)
        if int(slk.min())<margin:margin=int(slk.min());worst=sl.start+int(np.argmin(slk))+1
        ratio=max(ratio,float(np.max(np.abs(err)/tol)))
        tested+=len(k)
    print(j,tested,margin,flush=True)
    if quick:return
    assert tested==N and margin>0
    kmx=core.K.kmx_text(c,list(range(21))+list(range(23,32)))
    path=HERE/('m6_%d'%j)/'phase_backend.kmx'
    path.write_bytes(kmx.encode())
    from audit_cost import count
    audit=count(path)
    assert audit['expected']==doc['arithmetic'] and audit['phases']['direct_t']==1
    assert audit['phases']['arbitrary']==33 and len(audit['arbitrary_wires'])<=4
    doc.update(phase_charge=objective(margin),audit=audit,
        strictly_below_for_everything_else=58000/35-objective(margin)-doc['arithmetic'])
    doc.update(checked=tested,margin=margin,worst_margin_x=worst,max_ratio=ratio,
               restored=True,actual_kmb=False,kmx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               scope='35-wire backend. Input U, v, saturated scale. External small-x offset and numeric frontend. Sampled one HMR assignment per input.')
    save('m6_%d/backend.json'%j,doc)
if __name__=='__main__':
    for j in (0,1):run(j,'--quick' in sys.argv)
