# SPDX-License-Identifier: Apache-2.0
"""D-CHEM-0032 for smaller grids. The complete H16 space fits alongside all five late monomials."""
from receipt92 import *
from schedule96 import *
import council96 as c
from orientation import pure
import bank_solver82 as bank
def omega(x,y):
    # Reconstruct the short bank with the identical feature/output bases as the solver.
    P=bank.output_basis(16,87)
    delta=bank.pack5(x^y)
    base,V=bank.materialize(delta,P,12)
    full=(base[:,None]^((bank.features(12)@V@P)&1)).reshape(-1,30)
    wd=bank.unpack5((full.astype('u4')@(np.uint32(1)<<np.arange(30,dtype='u4')))).astype('u1')
    wd|=(wd&32)<<1
    xx=np.vstack((x,np.tile(x[-1],(len(wd)-len(x),1))))
    yy=xx^wd
    assert np.array_equal(yy[:len(y)],y)
    best=None
    for seed in [80,85,93,191,210]:
        op,st=sym85.compile80(xx,yy,seed=seed,beam=96)
        assert st['L']<=12 and st['m']<=16
        ccx=sym85.verify_trace(op,x,y)['ccx']
        if best is None or ccx<best[0]:best=ccx,op,st
        if ccx<=st['H']+90:break
    return best[1],dict(best[2],method='omega_12',physical_rows=len(x),padded_rows=len(xx))
def groups(X,fan,perm,seed):
    gg=c.axes(perm)
    m=len(fan)
    out=[]
    for i,cols in enumerate(gg):
        d=min(14 if m==22 else 12,5*m-len(X)+1)
        d-=d%2
        ps,meta=f.solve84(X[:,cols],list(range(d,1,-2)),seed+i,20,4)
        out.append(dict(meta,cols=cols,pairs=[(col.xor(fan,s),a,b,F,G) for s,a,b,F,G in ps]))
    return out
def terminal(x,y,mode,seed=89,perm=(0,1,2,3)):
    d=col.dbits(x^y)
    assert np.array_equal(col.gd(x),col.gd(y))
    H=(len(x)+15)//16
    base=c.highbase(4,{17+7*j:col.pack(col.gd(x[::16,j])) for j in range(5)},H-1)
    assert all(v.bit_length()<=H for v in base.values())
    X,idx,fan=f.coeffs(x,y)
    assert len(idx)==mode and len(X)==H
    # First try an interpolated terminal bank. If the short bank has too many
    # independent coordinates, retain the whole high space with spare wires.
    interp=None
    for short in (True,False):
        gr=groups(X[:-1] if short else X,fan,perm,seed)
        if not short:break
        try:
            T,steps=c.extension(d,base.values(),[p for g in gr for p in g['pairs']],H-1,4)
        except (ValueError,AssertionError):continue
        interp=dict(T=hex(T),steps=steps,extra_lows=(len(d)-1)%16)
        break
    dim=H-int(interp is not None)
    # Synthesize a complete independent high basis before any conditional writes.
    # Unlike a singleton interpolation, this retains every coordinate of the final bank.
    q=base.copy();ev=[]
    rng=np.random.default_rng(seed)
    mask=(1<<dim)-1
    B=leader._lookup(q,mask)
    assert len(B)==len(q)==13 and H-len(B)+5<=82
    for t in range(46,46+dim-len(base)):
        for trial in range(1000):
            keys=[v for v in q if v<128]
            a,b=[sum(1<<int(w) for w in rng.choice(keys,size=min(len(keys),5),replace=False)) for _ in range(2)]
            v=c.flin(a,q)&c.flin(b,q)
            if interp is not None and c.lift(v&mask,T,dim)!=v:continue
            if leader._solve(B,v&mask) is None:
                q[t]=v;ev.append(('new',t,a,b,v));B=leader._lookup(q,mask);break
        else:raise ValueError('high basis')
    assert len(q)==dim
    steps=[]
    for i,g in enumerate(gr):
        low=c.low_group(g['cols'],list(range(123,128)))
        if i!=2:
            ev.extend(low)
            ev.extend(c.emit47pair(p,g['cols'],B) for p in g['pairs'])
        else:
            rem=g['pairs'];ev.extend(low[:3])
            for stage in range(3,6):
                now=[p for p in rem if (p[1]|p[2])>>stage==0]
                rem=[p for p in rem if (p[1]|p[2])>>stage!=0]
                ev.extend(c.emit47pair(p,g['cols'],B) for p in now)
                steps.append(len(now))
                if stage<5:ev.append(low[stage])
            assert not rem
        ev.extend(c.finish_low(low))
    term=leader._terminal_185(base,q,H)
    assert term is not None
    ev.extend(term)
    out=[11+7*(i//6)+i%6 for i in range(30)]
    op,st=c.compiler(5,4,d,out,base,ev,c.gauged(5),c.gauged(5))
    assert sym85.verify_trace(op,x,y)['ccx']==st['W']+st['lo']+st['hi']
    return op,dict(st,method='terminal_345',H16=H,interpolation=interp,perm=list(perm),seed=seed,m=len(idx),codimensions=[g['codim'] for g in gr],late_writes=steps)
def regular(x,y,m):
    for seed in [89,91,94,105]:
        try:return terminal(x,y,m,seed)
        except (ValueError,AssertionError,IndexError) as err:
            print('terminal retry',seed,repr(err),flush=True)
    ops,meta=sym85.compile80(x,y,seed=80,beam=96)
    return ops,dict(meta,method='planes80')
if __name__=='__main__':
    checkenv()
    from orientation import planted_shift
    for n in (1346,1219):
        rng=np.random.default_rng(n)
        def rows(n):return rng.integers(0,2,size=n,dtype='u1')
        def word(u):
            x=(u.reshape(-1,5,6)@(1<<np.arange(6))).astype('u1')
            return x|((x&32)<<1)
        x=word(rows((n,30)))^planted_shift(n)[:,:5]
        for m in (20,22,16):
            H=(n+15)//16
            P=bank.output_basis(m,87)
            Z=(bank.features(12)@rows((H,12,m))@P)&1 if m==16 else ((rows((H,16,m))@P)&1)^rows((1,16,30))
            delta=word((Z^rows((H,1,30))).reshape(-1,30)[:n])
            y=x^delta
            start=time.monotonic()
            op,st=omega(x,y) if m==16 else terminal(x,y,m)
            v=sym85.verify_trace(op,x,y)
            b=sym87.replay(op,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
            assert v['ccx']==b['ccx'] and not any(b['errors'].values())
            print(n,m,st,v,b,time.monotonic()-start,flush=True)
