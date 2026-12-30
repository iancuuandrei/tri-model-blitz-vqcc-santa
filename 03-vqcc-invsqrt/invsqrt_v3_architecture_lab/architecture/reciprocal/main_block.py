"""Emitted isolated MAIN block for the reciprocal-coordinate numerator.
The low bit U0 is supplied clean. The endpoint is not compiled here.
Top is measured in its actual END polarity. External END sign obligations
are treated as zero. Local random HMR assignments check internal cleanup.
"""
from audit import *
import core,bm
V=list(range(15,22));F=[22,23,25]
U=[31,30,28,24,*range(0,15),29]
RESERVED=100001
def build(release=True):
    c=core.Tape(36)
    c.variant='root'
    c.free=[35,32,33,26,34,27]
    c.live=30
    assert sorted(V+F+U+c.free)==list(range(36))
    game=core.NW.game_add;plus=core.plus;row=core.row
    def add(c,src,tgt,*a,**kw):
        old=c.extra
        if release and c.tags[-1][1]=='BM' and tgt[0]!=31:c.extra=old+[RESERVED]
        try:return plus(c,src,tgt,*a,**kw)
        finally:c.extra=old
    def top(c,src,tgt,cin,debts,C,*a,**kw):
        if not release or c.tags[-1][1]!='BM_HEAD':return game(c,src,tgt,cin,debts,C,*a,**kw)
        assert C==3
        old=c.free;c.free=old+[RESERVED];c.live-=1
        try:return game(c,src,tgt,cin,debts,4,*a,**kw)
        finally:c.free=old;c.live+=1
    def hook(c,s,src,tgt,*a,**kw):
        if release and tgt[0]==31:
            c.install(len(c.ops),lambda:c.ops.append(('MARK_RELEASE',)))
        return row(c,s,src,tgt,*a,**kw)
    try:
        core.NW.game_add=top;core.plus=add;bm.row=hook
        cfg=dict(angles=[1<<28]*33,mask=[False]*33)
        reg,close=bm.mainstage(c,U,V,F,cfg)
        assert reg==U+[27,34,26,33],reg
        forward=c.ops.copy()
        backward=c.rev(c.ops)
    finally:
        core.NW.game_add=game;core.plus=plus;bm.row=row
    c.ops=[];c.x(reg[23]);c.ops.append(('HMR',reg[23],c.top_measure))
    started=False;counts={'CX':0,'X':0}
    for op in backward:
        g=op[0]
        if g=='MARK_RELEASE':
            assert not started
            m=c.hmr(31)
            started=True
            continue
        if not started:
            assert RESERVED not in op
            c.ops.append(op)
            continue
        nq={'X':1,'CX':2,'CCX':3,'ANDC':3,'ANDE':3,'CANDE':3,'CANDC':3,'CCZ':3,'Z':1,'CZ':2,'HMR':1,'CREDIT':1}.get(g,0)
        if 31 in op[1:1+nq]:
            assert g in ('X','CX') and op[nq]==31 and (len(op)==1+nq or op[nq+1] is None),op
            counts[g]+=1
            if g=='X':c.neg(m)
            else:c.z(op[1],m)
        else:
            c.ops.append(tuple(31 if i==RESERVED else i for i in op))
    assert started==release
    backward=c.ops.copy()
    assert not any(RESERVED in o for o in backward)
    return c,forward,backward,reg,dict(released=release,raw_forward=c.toffolis_exp(forward),
             raw_reverse=c.toffolis_exp(backward),redirected=counts,peak=36,rows=len(c.rows))
def check(name='trial1',limit=N):
    control=build(False)[-1]
    c,forward,backward,reg,trial=build(True)
    print(control,trial,flush=True)
    cfg=json.loads((here/(name+'.json')).read_bytes())
    bad=0;bad_y=0;bad_sign=0;bad_zero=0
    for i in range(1,limit+1,65536):
        x=np.arange(i,min(i+65536,limit+1),dtype=np.int64)
        n,k,q,D,r,C,P,uu,Y,L=calc(x,cfg)
        sim=core.K.Sim(len(x),36,seed=30000+i)
        sim.set_word(V,q&127);sim.set_word(F,np.minimum(k,7));sim.set_word(U,uu)
        before=sim.q.copy()
        for m in [*c.owed.values(),c.join_sign]:sim.bits[m]=np.zeros(len(x),bool)
        sim.run(forward)
        seen=sim.get_word(reg[2:])^((1<<22)-1)
        bad_y+=int(np.sum(seen!=(Y&((1<<22)-1))))
        sim.run(backward)
        bad_zero+=int(np.sum(sim.q[31]))
        bad+=int(np.sum(np.any(sim.q!=before,axis=0)))
        bad_sign+=int(np.sum(sim.sign))
        if i==1:print('first',bad,bad_y,bad_sign,bad_zero,flush=True)
    out=dict(variant=name,domain=limit,before=control,after=trial,mismatched_words=bad_y,unclean_data=bad,sign_errors=bad_sign,unclean_q31=bad_zero,
             scope='Isolated MAIN with dummy bit-0 angle. Original higher endpoint absent, zero external sign controls, top measured in END polarity and sampled internal outcomes. Costs before lowering.')
    (here/(name+'_main_'+str(limit)+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)
if __name__=='__main__':check(limit=int(sys.argv[1])if len(sys.argv)>1 else N)

