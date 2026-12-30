# SPDX-License-Identifier: Apache-2.0
"""m=6 replacement for BM + BM_TAIL from a signed 23-bit remainder.
No external taps and no uncomputed global phase. 35 physical wires,
14 explicit division rows and six tail steps. The high-quotient
decoder, the header, and the complete frontend are outside this block.
"""
from short_idle import *
from centre_odd import core,price
def emitter(taps,header=None):
    c=core.Tape(35);c.reclaim(range(22,32))
    r=list(range(23));v=list(range(23,29));k=list(range(29,32))
    src=[core.ONE]+v+[core.ONE]
    if header is not None:header(c,r,v,src)
    def tap(key):
        for name,i in taps:
            if key!=name:continue
            if name=='const':c.x(r[0])
            else:c.cx((v if name=='v' else k if name=='k' else r)[i],r[0])
    c.tag('BM')
    for key in ('const','v','k','input','post14'):tap(key)
    for t in range(13,-1,-1):
        core.row(c,r[t+9],src,r[t:t+9])
        if t:tap('post'+str(t))
    c.tag('BM_TAIL')
    for j in range(1,7):
        s=r[9-j]
        if j==2:ref=s
        low=int(j==6);win=r[low:9-j];sub=src[j+low:]
        for x in win:c.xor(x,core.ONE,s)
        if j==3:
            a,b=src[j-2],src[j-1]
            c.xor(s,a,ref);core.plus(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        else:
            if j==2:c.x(s)
            core.plus(c,sub,win,s if j<=2 else src[j+low-1])
            if j==2:c.x(s)
        for x in win:c.xor(x,core.ONE,s)
    return c

def inputs(db,u):
    keys,A=taps6(db,u)
    keep=[i for i,(tag,b) in enumerate(keys) if tag in ('const','v','k') or tag.startswith('post') and int(tag[4:])<=14]
    # At the entry R14[1..13] = U[1..13].
    return ([keys[i]for i in keep]+[('input',b)for b in range(1,14)],
        np.column_stack([A[:,keep],((u[:,None]>>np.arange(1,14))&1).astype(np.uint8)]))

def optimize(j):
    db=front(j);ref=cache();t,q,c=formula(j)
    f=q+c+1
    u,ww=observables(db,f)
    er=[((w.astype(np.uint64)<<28)-ref['ref']).view(np.int64)for w in ww]
    fs=(f&~1)+(t&1)
    assert not all_pairs(fs)
    p=db['p'].astype(np.int64);old=(p>>6)&1
    base=json.loads((HERE/('parity%d.json'%j)).read_text())[0]['fit']
    alts=json.loads((HERE/('idle%d.json'%j)).read_text())['candidates']
    best=-1<<62
    for sol in [base]+[x['reoptimized']for x in alts]:
        both=np.array([ref['tol']-np.abs(e+apply(w,sol['delta'])+sol['bias']) for w,e in zip(ww,er)])
        mins=both.min(0);lim=int(both.max(0).min())
        ix=np.flatnonzero(mins<lim)
        keys,A=inputs(db[ix],u[ix]);target=both[:,ix].argmax(0)^old[ix]
        order=np.argsort(mins[ix]);lo=0;hi=len(order)+1
        while hi-lo>1:
            mid=(lo+hi)//2
            t0=order[:mid]
            if analyze(A[t0],target[t0])[1] is not None:lo=mid
            else:hi=mid
        if lo<len(order):lim=int(mins[ix[order[lo]]])
        t0=order[mins[ix[order]]<lim]
        rank,s,null=analyze(A[t0],target[t0])
        assert s is not None
        print(j,'pre-fit',lim,len(t0),flush=True)
        for t0 in sorted(null,key=lambda z:z.bit_count()):
            if (s^t0).bit_count()<s.bit_count():s^=t0
        used=[x for i,x in enumerate(keys) if s>>i&1]
        decision=old.copy()
        for sl in batches():
            keys1,A1=inputs(db[sl],u[sl])
            assert keys==keys1
            if s:decision[sl]^=np.bitwise_xor.reduce(A1[:,[i for i in range(len(keys)) if s>>i&1]],1)
        w=np.where(decision,ww[1],ww[0])
        test=lp(w,sol,ref,0)
        print(j,'after fit',test.get('margin'),test.get('negative_screen'),flush=True)
        if test.get('margin',-1<<62)>best:
            best=test['margin'];ans=dict(j=j,cnot=used,phase_fit=test)
    assert best>0
    save('body_select%d.json'%j,ans)
    return ans
def verify(j):
    cfg=json.loads((HERE/('body_select%d.json'%j)).read_text())
    c=emitter(cfg['cnot']);rev=c.rev(c.ops)
    assert c.peak==35
    db=front(j);ref=cache();t,q,c3=formula(j)
    f=((q+c3+1)&~1)+(t&1)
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
        s=core.K.Sim(len(p),35,seed=sl.start+813)
        s.set_word(range(23),r);s.set_word(range(23,29),v)
        s.set_word(range(29,32),np.minimum(k,7))
        start=s.q.copy();s.run(c.ops)
        assert not s.q[32:].any() and np.array_equal(start[23:32],s.q[23:32])
        code=s.get_word(range(2,23))^((1<<21)-1)
        # Reconstruct the quotient prefix using the *visible* top digit.
        ell=code>>20
        recovered=((1<<14)+d*(1-2*ell))//(4*d)
        assert np.array_equal(recovered,h)
        top.update(np.unique(h).tolist())
        np.bitwise_or.at(conf,v,1<<(h&1).astype(np.uint8))
        y=(recovered<<21)|code
        y0,res0=E.main_m(q,u&~1,6)
        y1,res1=E.main_m(q,u|1,6)
        residue=s.get_word([0,1])
        assert np.all(((y==y0)&(residue==(res0&3)))|((y==y1)&(residue==(res1&3))))
        w=T.obs_standard(y,k)
        err=((w.astype(np.uint64)<<28)-ref[sl]['ref']).view(np.int64)+apply(w,fit['delta'])
        tol=ref[sl]['tol']
        margin=min(margin,int(np.min(tol-np.abs(err))))
        ratio=max(ratio,float(np.max(np.abs(err)/tol)))
        s.run(rev)
        assert not s.ang.any() and not s.sign.any() and np.array_equal(start,s.q)
        tested+=len(k)
    assert margin==fit['margin']>0 and tested==N
    assert umin-16>=-(1<<20) and umax-16<(1<<20)
    doc=dict(variant=SPECS[j]['name'],checked=tested,peak=c.peak,price=price(c),
      cnot_count=sum(key!='const' for key,b in cfg['cnot']),x_count=sum(key=='const' for key,b in cfg['cnot']),
      restored=True,margin=margin,phase=objective(margin),max_ratio=ratio,bias=0,
      h_values=sorted(top),v_only_ambiguous=int((conf==3).sum()),v_plus_high_bit_ambiguous=0,
      u_range=[umin,umax],grid_duplicates=0,actual_kmb=False,
      scope='Numerical words before BM. Actual gate sweep in BM, BM_TAIL and reverse with one sampled HMR trajectory per x. Numerical decoding and phase after BM.')
    print(doc,flush=True)
    save('body%d.json'%j,doc)
if __name__=='__main__':
    for j in (0,1):
        if not (HERE/('body_select%d.json'%j)).exists():optimize(j)
        verify(j)
