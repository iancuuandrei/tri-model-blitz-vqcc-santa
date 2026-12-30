"""Second Q36 realization. Use nonnegative subwords and share Boolean terms."""
from correction import *
from logic import plain

def xor_fn(c,src,dst,table):
    # For sufficient clean scratch use an XOR-AND factorization of all
    # quadratic residuals. Otherwise the reversible shared ANF compiler wins.
    from streaming import xag,cost_partition
    choices=[]
    def attempt(fn):
        at=len(c.ops);state=c.free[:];peak=c.stage_peaks[c.tags[-1][1]];pk=c.peak
        fn()
        seq=c.ops[at:];del c.ops[at:]
        choices.append((c.toffolis_exp(seq),len(seq),seq,c.stage_peaks[c.tags[-1][1]],c.peak))
        assert set(c.free)==set(state)
        c.free=state;c.stage_peaks[c.tags[-1][1]]=peak;c.peak=pk
    n=len(src)
    attempt(lambda:lookup(c,src,dst,table))
    if n<=8:
        for lo in range(1,n+1):
            if cost_partition(n,lo)<=len(c.free):attempt(lambda:xag(c,src,dst,table,lo=lo))
    # Also try a change to complemented high digits and a folded coordinate
    # frame. These are inexpensive on the arithmetic benchmark.
    def changed(piv,neg,fold):
        at=len(c.ops)
        for i in range(n):
            if neg>>i&1:c.x(src[i])
        for i in range(n):
            if fold>>i&1:c.cx(src[piv],src[i])
        undo=c.mirror(c.ops[at:])
        vs=[table[(i^(fold if i>>piv&1 else 0))^neg] for i in range(1<<n)]
        lookup(c,src,dst,vs)
        c.ops.extend(undo)
    if n>2:
        for neg in [0,(1<<n)-1]:
            for fold in [0,(1<<(n-1))-1]:
                if neg or fold:attempt(lambda:changed(n-1,neg,fold))
    _,_,best,peak,pk=min(choices,key=lambda a:a[:2])
    c.ops.extend(best);c.stage_peaks[c.tags[-1][1]]=peak;c.peak=pk

def add_unsigned(c,src,target,table,limit):
    # Compute only live columns. Negative summands have been turned into
    # subtractions in the surrounding complement frame.
    assert min(table)>=0
    hi=min(len(target),int(max(table)).bit_length())
    while hi>0:
        lo=max(0,hi-limit)
        v=(table>>lo)&((1<<(hi-lo))-1)
        if lo==len(target)-1:
            xor_fn(c,src,target[lo:],v)
        elif max(v):
            word=c.alloc(hi-lo);at=len(c.ops)
            xor_fn(c,src,word,v)
            undo=c.mirror(c.ops[at:])
            add_mod(c,word,target[lo:])
            c.ops.extend(undo)
            c.free_(word)
        hi=lo

def optimized_pair(c,idx,k,j,tgt):
    e,s=k[j:j+2]
    c.cx(s,e)
    for w in tgt:c.cx(s,w)
    cut=6-j;hi,lo=idx[cut:],idx[:cut]
    a=np.arange(2<<len(hi));b=np.arange(2<<len(lo))
    upper=operand(j,(a%(1<<len(hi)))<<cut,a>>len(hi),False)
    lower=operand(j,b%(1<<len(lo)),b>>len(lo),False)-operand(j,0,b>>len(lo),False)
    # The unpatched high part ranges from -8..19 or -64..71.
    # An offset at just one column avoids a series of sign-extended loads.
    sh=3 if not j else 6
    limit=min(len(c.free),getattr(c,'pcut',3))
    add_unsigned(c,hi+[e],tgt,upper+(1<<sh),limit)
    c.flip(tgt)
    if sh<len(tgt):plus_one(c,tgt[sh:])
    add_unsigned(c,lo+[e],tgt,-lower,limit)
    c.flip(tgt)
    patch_pair(c,j,idx,e,tgt)
    for w in tgt:c.cx(s,w)
    c.cx(s,e)

def plus_one(c,tgt):
    if len(c.free)>=2 and NW.plan(max(0,len(tgt)-2),len(c.free))[0] is not None:
        plus(c,[ONE],tgt)
    else:
        w=c.alloc()[0];c.x(w);add_mod(c,[w],tgt);c.x(w);c.free_([w])

def partial_lift(c,P,c0,ext,after):
    a=P[12:18]
    for w in a:c.cx(P[18],w)
    xor_fn(c,a+[P[6],c0],ext,complete(carry_data(after)))
    for w in a:c.cx(P[18],w)

def build_compact(c,P,tcut=3,pcut=3):
    idx=P[11:];k=P[7:11]
    c.pcut=pcut
    c.tag('T_HIGH')
    c.x(P[-1])
    carry=c.alloc()[0];top=P[:7]+[carry]
    add_unsigned(c,idx,top,(BASE>>3)&255,tcut)
    c.tag('T_LOW')
    frac=c.alloc(3)
    xor_fn(c,idx,frac,BASE&7)
    tgt=frac+top
    c.pair_accumulator=tgt
    for j in (0,2):
        c.tag('PAIR'+str(j))
        optimized_pair(c,idx,k,j,tgt)
    c.tag('FRACTION_RESTORE')
    at=len(c.ops);debt=[c.hmr(w) for w in frac]
    def undo():
        xor_fn(c,idx,frac,BASE&7)
        c.repairing=True
        for j in (0,2):optimized_pair(c,idx,k,j,frac)
        c.repairing=False
        for w,m in zip(frac,debt):c.z(w,m)
    c.install(at,undo);c.free_(frac);c.x(P[-1])
    c.tag('LIFT_IN')
    ext=c.alloc(3)
    c.pair_carry=[carry]+ext
    partial_lift(c,P,carry,ext,False)
    c.tag('LIFT_ADD')
    add_mod(c,[carry]+ext,P[7:])
    c.tag('LIFT_RESTORE')
    at=len(c.ops);marks=[c.hmr(w) for w in ext]
    def back():
        partial_lift(c,P,carry,ext,True)
        for w,m in zip(ext,marks):c.z(w,m)
    c.install(at,back);c.free_(ext)
    c.cx(P[7],carry)
    return [carry]+P

