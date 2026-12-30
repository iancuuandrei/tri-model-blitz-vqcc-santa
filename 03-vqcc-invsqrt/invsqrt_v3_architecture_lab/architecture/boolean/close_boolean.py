"""Close the reversible 9+10 divider, measure the full circuit and emit KMB."""
from shift import transfer
from decode import recovery
from synthesis import *

def numeric(x):
    k,n,q,d,g=inputx(x)
    out=first9(g,d,tbl=rule())
    p=second(out,d)
    u=(2*p+1)^np.array([0,1,3],np.int64)[np.maximum(0,k-7)]
    y,r=main(q,u)
    return k,q,p,u,y,r

def outside(keep=False,extra_width=0):
    ph=read(HOME/'phase.json')
    coeff=dict(impl.coeff,angles=[(1<<(28+i))+a for i,a in enumerate(ph['delta'])])
    c=Tape(36);c.variant='root'
    c.tag('LOW')
    c.alloc(12);c.free_([0])
    erased=[1,2,13]
    at=len(c.ops)
    if keep:
        for i,q in enumerate(erased):c.swap(q,36+i)
    else:
        debt=[c.hmr(w) for w in erased]
        c.install(at,lambda:[c.z(q,b) for q,b in zip(erased,debt)])
    c.free_(erased)
    if extra_width:
        assert keep
        # 36..38 hold the live residue. Only the remaining temporary
        # wires may be borrowed by the central inverse adders.
        c.extra=list(range(39,extra_width))
    old,oldc=impl.numeric,impl.coeff
    impl.numeric=numeric
    impl.coeff=coeff
    impl.classes.cache_clear()
    try:
        P=impl.second_stage(c,D[:])
        U=impl.seed(c,P)
        reg,finish=impl.W.top(c,U,V,F[:3],coeff)
        undo=c.rev(c.ops)
        impl.end(c,reg);finish()
        ledger=c.summary()
    finally:
        impl.numeric,impl.coeff=old,oldc
        impl.classes.cache_clear()
    c.ops.extend(undo)
    if not keep:assert c.ops[-3:]==[('Z',q,b) for q,b in zip(erased,debt)]
    norm,back=impl.W.front(c)
    norm.append(('ANDE',22,25,26))
    ledger=[('NORM_ROOT_CENTRE',22,36,price(c,norm),price(c,back))]+ledger
    assert sum(a+b for _,_,_,a,b in ledger)==price(c)+price(c,norm)+price(c,back)
    return c,norm,back,ledger

def global_bits(ops,offset):
    # Classical measurement namespaces of the small compilers are local.
    idx={'HMR':(2,), 'INV':(1,), 'PUSH':(1,), 'CREDIT':(2,3),'BST0':(1,2),
         'CANDC':(4,),'CANDE':(4,),'X':(2,), 'CX':(3,), 'Z':(2,),
         'CZ':(3,), 'CCZ':(4,), 'ZP':(3,), 'NEG':(1,)}
    for t in ops:
        if t[0] in ('BBEG','BEND'):continue
        if not offset or t[0] not in idx:yield t;continue
        v=list(t)
        for k in idx[t[0]]:
            if k<len(v) and v[k] is not None:v[k]+=offset
        yield tuple(v)

def build(cap=36,keep=False,shift_fn=transfer,dec_fn=recovery,borrow=False):
    assert not keep or cap>=39
    # The original little compilers reserve a 36-wire physical bank.
    # Their normal scratch allocator stays unchanged. Only the reverse
    # carry scheduler is given the extra free slots at this point.
    import gates9
    old=gates9.Tape
    class Spacious(Tape):
        def __init__(self,width):
            super().__init__(width)
            self.extra=list(range(36,cap))
    try:
        if borrow:gates9.Tape=Spacious
        a,_,_=head9()
        b=tail10(True)
        j,w=join(True)
    finally:gates9.Tape=old
    assert w==D
    v=shift_fn(cap)
    dec=None if keep else dec_fn(cap)
    c,norm,restore,ledger=outside(keep,cap if borrow else 0)
    outer=sum(p+q for _,_,_,p,q in ledger)
    begin=[];end=[]
    for t in (a,v,b,j):
        begin.extend(global_bits(t.ops,c.nbits))
        end=list(global_bits(t.rev(t.ops),c.nbits))+end
        c.nbits+=t.nbits
    if dec is not None:
        c.ops[-3:-3]=list(global_bits(dec.ops,c.nbits))
        c.nbits+=dec.nbits
    c.ops=norm+begin+c.ops+end+restore
    items=[(name,price(t),price(t,t.rev(t.ops)))for name,t in zip(('head','transfer','tail','join'),(a,v,b,j))]
    items.append(('residue',0,price(dec) if dec else 0))
    total=sum(x+y for _,x,y in items)
    assert total+outer==price(c)
    c.cap=c.next=cap
    assert max([36,39 if keep else 36,v.peak,dec.peak if dec else 0])==cap
    c.peak=cap
    ph=read(HOME/'phase.json')
    core_cost=sum(x+y for name,x,y in items if name in ('head','tail','join'))
    extra=dict(borrowed_for_divider=list(range(36,cap)),borrowed_for_central=list(range(39,cap)),base_linear=core_cost) if borrow else {}
    data=dict(width=cap,keep=keep,stages=items,outside_ledger=ledger,synthesis=total-core_cost,
        transfer=v.summary(),decoder=[] if keep else [(k,t,p,a) for k,t,p,a,b in dec.summary()],
        measured_first=total,outside=outer,strict_budget=58000/cap-outer-core_cost-ph['charge'],**extra)
    return c,data

def publish(name,cap=36,keep=False,shift_fn=transfer,dec_fn=recovery,borrow=False):
    c,data=build(cap,keep,shift_fn,dec_fn,borrow)
    print(data['stages'],data['synthesis'],flush=True)
    impl.W.verify(c,read(HOME/'phase.json'),numeric,8192)
    return impl.W.emit(c,data,HOME/name,read(HOME/'phase.json'))

if __name__=='__main__':publish('first36')

