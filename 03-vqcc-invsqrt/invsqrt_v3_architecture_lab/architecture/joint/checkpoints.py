"""Cross-check emitted first-stage operations against mathematical checkpoints."""
from symmetric import *
from network import build as build_wide
from minimal import build_minimal
import time

def word(sim,exprs):
    u=np.zeros(sim.n,dtype=np.int64)
    for j,e in enumerate(exprs):
        v=np.full(sim.n,bool(e&1))
        for i in indices(e):v^=sim.q[i]
        u|=v.astype(np.int64)<<j
    return u

def inspect_stage(c,D,x,seed):
    k,_,q,d,g=inputx(x)
    want,rs,cs,_,_=columns(g,d,'binary',True,GROUPS)
    s=K.Sim(len(x),c.cap,seed=seed)
    s.set_word(range(15),g);s.set_word(V,q);s.set_word(F,k)
    init=s.q.copy()
    s.set_word([c.rare],k==9)
    events=[]
    for i,stop,expr,end,tgt in c.checks:
        if expr:
            for j in range(len(expr)//3):events.append((stop,0,i,expr[3*j:3*j+3]))
        events.append((end,1,i,tgt))
    for i,j,stop,slots,_ in getattr(c,'handoffs',[]):
        events.append((stop,0,i,list(map(var,slots))))
    at=0
    for stop,typ,i,regs in sorted(events,key=lambda e:e[:2]):
        s.run(c.ops[at:stop]);at=stop
        if typ:
            expected=rs[5-i][0]>>max(2*i,0)
            got=s.get_word(regs,True)
        else:
            expected=cs.pop(0)[0]
            got=word(s,regs)
        assert np.array_equal(got,expected),(i,typ,x[got!=expected][:5])
    assert not cs and len(events)==22
    s.run(c.ops[at:])
    assert np.array_equal(s.get_word(D,True),want)
    assert not s.q[c.free].any()
    inv=c.rev(c.ops)
    pos=0
    if hasattr(c,'features') or hasattr(c,'feature_forms'):
        if hasattr(c,'features'):
            marker,regs=c.features
            regs=list(map(var,regs))
        else:
            marker,regs=c.feature_forms
        pos=next(i+1 for i,o in enumerate(inv) if o is marker)
        s.run(inv[:pos])
        _,features=recover(want,d,True)
        assert len(regs)==7
        expected=sum(v<<j for j,(v,_) in enumerate(features))
        got=word(s,regs)
        assert np.array_equal(got,expected),x[got!=expected][:5]
    s.run(inv[pos:])
    assert not np.any(s.q!=init) and not np.any(s.sign)
    return dict(handoffs=15,curved_states=7,feature_bits=7 if pos else 0,
        quotient_mismatches=0,dirty_scratch=0,return_mismatches=0,phase_mismatches=0)

def main():
    cases={'seven43':build_exact,'q43':lambda:build_compact(43),'q36':build_minimal,'wide':lambda:build_wide(146)}
    report={}
    for name,fn in cases.items():
        c,D=fn()
        start=time.monotonic()
        limit=N if name!='wide' else 32768
        if name=='q43':
            n=c.checks[-1][3]
            assert exact_ops==c.ops[:n]
        if name=='seven43':exact_ops=c.ops[:c.checks[-1][3]]
        for k in range(0,limit,65536):
            x=np.arange(k+1,min(k+65536,limit)+1,dtype=np.int64)
            if limit!=N:x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
            entry=inspect_stage(c,D,x,7321+k)
        report[name]=dict(entries=limit,scope='all' if limit==N else 'sample',**entry)
        print(name,report[name],round(time.monotonic()-start,1),'s',flush=True)
    report['same_forward_prefix_seven43_q43']=True
    (ROOT/'checkpoints.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

