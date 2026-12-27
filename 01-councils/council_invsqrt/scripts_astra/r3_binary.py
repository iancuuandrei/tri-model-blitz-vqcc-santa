"""Issue the actual m=6, F24 wave-10 prefix, divider, recode, class loader and four-lane router as an isolated block. No KMX or KMB."""
from r3_numeric import *
from r2_verify import Sim
from core import Tape
from bm import mainstage
import scale,oracle,endpoint
from collections import Counter
import random
def block(key,Q=35,replay=False):
    c=Tape(Q);c.variant=60;c.alloc(9)
    info=json.loads(Path('r3_fits.json').read_text())[key]
    m=6;F=list(range(4));v=list(range(4,10));U=list(range(10,31));N0=1<<27
    data=load('d6');truth=load('truth')
    def coords(x,tag,raw=False):
        k=main_k(x,'d6');z=data[x-1];d=z['d'].astype(np.int64)
        u=n6(z,k,info['model'],info['bias'])
        if raw:return k,d,u
        u=u^np.array([0,1,3,2])[np.maximum(0,k-7)]
        y,r=do_div(N0+u,m,d,6,0,'r',True)
        return k,d>>1,z['p'].astype(np.int64),u,y,r
    oracle.words=coords;scale.specs.cache_clear()
    Fl=scale.saturate(c,F,U,v)
    reg,finish=mainstage(c,U,v)
    undo=c.rev(c.ops)
    b=info['bits']
    coeff=dict(add_t=False,angles=[0]*(33-b)+info['angles'],mask=[False]*33,mode=4,complement=False)
    extra=endpoint.endpoint(c,Fl,v,reg,coeff)
    finish()
    log=c.summary()
    c.ops.extend(undo)
    prices=Counter()
    for op in c.ops:
        if op[0]=='ZP':
            a=op[2]
            if a%(1<<61):prices['arbitrary']+=1
            elif a%(1<<62):prices['direct']+=1
    out=dict(tag=key,stages=log,endpoint=extra,rotations=prices,products=c.toffolis_exp(),Q=Q)
    print(out,flush=True)
    if not replay:return out
    rng=random.Random(92173)
    pos=[i for i,o in enumerate(c.ops) if o[0]=='ZP']
    stats=Counter()
    for x in chunks():
        I=idx(x);k,d,u=coords(x,60,True)
        assert np.all(sg(u,21)==u)
        sim=Sim(len(x),Q,rng)
        sim.load(F,k);sim.load(v,d>>1);sim.load(U,u);q0=sim.q.copy()
        ph=np.zeros(len(x),np.uint64);i=0
        def plane(y):
            return np.unpackbits(np.frombuffer(y.to_bytes((len(x)+7)//8,'little'),np.uint8),bitorder='little',count=len(x)).astype(np.uint64)
        for t in pos:
            sim.run(c.ops[i:t]);o=c.ops[t]
            assert o[3] is None
            ph+=plane(sim.q[o[1]])*np.uint64(o[2]&MASK)
            i=t+1
        sim.run(c.ops[i:])
        ph+=plane(sim.sign)<<63
        assert sim.q==q0,('data',x[0])
        k,q,p,u,y,r=coords(x,60)
        obs=observable(y,k)
        expected=(obs.astype(np.uint64)<<28 & np.uint64(MASK^(1<<28) if b==32 else MASK))+scatter(obs,np.array(info['lp']['adjust'] if b==33 else [0]+info['lp']['adjust'],np.int64)).astype(np.uint64)
        assert np.all(ph==expected),('phase',x[np.flatnonzero(ph!=expected)[:8]],(ph-expected)[np.flatnonzero(ph!=expected)[:8]])
        sl=truth[I,1]-abs((ph-truth[I,0].view(np.uint64)).view(np.int64))
        stats['bad']+=int((sl<0).sum());stats['n']+=len(sl)
        if sl.min()<stats.get('margin',2**64):stats['margin']=int(sl.min());stats['margin_x']=int(x[sl.argmin()])
    assert stats['margin']==info['lp']['fit']['margin']
    out.update(checks=stats,peak=peak(),charge=price(b,stats['margin'],prices['direct']))
    print(stats,peak(),flush=True)
    return out
if __name__=='__main__':
    out={}
    for key in sys.argv[1:] or ['6p432','6p332','6n32']:
        try:out[key]=block(key,replay=True)
        except Exception as exc:
            import traceback;traceback.print_exc();out[key]=dict(error=repr(exc))
        Path('r3_binary.json').write_text(json.dumps(out,indent=2)+'\n')