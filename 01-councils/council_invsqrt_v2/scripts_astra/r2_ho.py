"""Actual Q35 replacement for Cut9/Lane1 FIVE+LIFT+RECOVER.
Read-only use of source with a local specialization; no competing files edited.
Source basis and circuit combinators credited to the Apache 2.0 Lane 1 release,
including vendor routines per its NOTICE. New code is Apache-2.0."""
from r2_sign import *
import inspect
from lift import kg
sys.path.insert(0,str(LS))
from core import K,A,NW,ONE,Tape
import folded,residue
from logic import evaluate
def rec4(c,inputs,target):
    # Store d in target while e,f are alive. After mixing e into target,
    # old d can be replayed in the measured-out e slot under its own phase bit.
    assert len(c.free)==4
    xs=inputs[:5]+[inputs[6]]
    rows=residue.carry_pair['gates']
    def term(j,fn):
        g=rows[j];evaluate(c,xs,g['left'],g['right'],fn)
    start=len(c.ops)
    for j in (0,1):
        p=c.alloc()[0];term(j,lambda u,w:c.and_compute(u,w,p));xs.append(p)
    release=c.mirror(c.ops[start:])
    term(2,lambda u,w:c.and_compute(u,w,target));xs.extend((target,None))
    e,f=c.alloc(2);xs.extend([e,f])
    term(4,lambda a,b:c.and_compute(a,b,e))
    term(5,lambda a,b:c.and_compute(a,b,f))
    term(6,lambda a,b:c.ccx(a,b,e))
    c.ccx(inputs[5],e,target)
    m=c.hmr(e)
    term(4,lambda a,b:c.cz(a,b,m))
    xs[8]=e
    term(2,lambda a,b:c.cand_compute(a,b,e,m))
    term(6,lambda a,b:c.cz(a,b,m))
    term(2,lambda a,b:c.cand_erase(a,b,e,m))
    b=c.hmr(f)
    term(4,lambda u,v:c.cand_compute(u,v,e,b))
    term(5,lambda u,v:c.cz(u,v,b))
    term(4,lambda u,v:c.cand_erase(u,v,e,b))
    c.free_([e,f])
    c.xor(target,xs[3],xs[7])
    term(3,lambda u,w:c.ccx(u,w,target))
    c.ops.extend(release);c.free_(xs[6:8])
def small_add(c,src,tgt,cin=None):
    if len(tgt)!=11:return regular(c,src,tgt,cin)
    assert len(c.free)==2 and len(set(src[3:]))==1 and cin==None
    start=len(c.ops)
    debt=NW.fwd(c,src,tgt,None)
    a,b,u,h=src[:4];x,y,z=tgt[:3]
    assert set(debt)==set(range(1,10))
    def inv():
        c.flip(tgt)
        t1,tp1=A._maj_compute(c,a,x,None)
        t2,tp2=A._maj_compute(c,b,y,t1)
        c.z(t1,debt[1]);c.z(t2,debt[2])
        A._maj_erase(c,a,x,None,t1,tp1)
        t3,tp3=A._maj_compute(c,u,z,t2)
        # debt[3] will be paid once by the first increment bit's toggle.
        # Drop carry two and repair a cubic phase under its outcome
        b2=c.hmr(t2)
        t=t2
        c.cand_compute(a,x,t,b2)
        c.z(t,b2);c.cx(t,b);c.cx(t,y);c.cz(b,y,b2);c.cx(t,y);c.cx(t,b)
        c.cand_erase(a,x,t,b2);c.free_([t])
        # Conditional +/-1 into high positions since addend is sign extended.
        for w in tgt[3:]:c.cx(h,w)
        c.cx(h,t3)
        helper=c.alloc()[0]
        for j in range(10,2,-1):
            if j in debt:
                c.z(tgt[j],debt[j]);c.z(h,debt[j])
            seq=[];kg([t3]+tgt[3:j],tgt[j],helper,seq)
            for op,*v in seq:
                if op=='erase':c.and_erase(*v,free=False)
                else:getattr(c,op.lower())(*v)
            if j in debt:c.z(tgt[j],debt[j])
        c.free_([helper])
        c.cx(h,t3)
        for w in tgt[3:]:c.cx(h,w)
        m3=c.hmr(t3);c.free_([t3])
        t1,tp1=A._maj_compute(c,a,x,None);t2,tp2=A._maj_compute(c,b,y,t1)
        c.z(t2,m3);c.cx(t2,u);c.cx(t2,z);c.cz(u,z,m3);c.cx(t2,u);c.cx(t2,z)
        A._sum_into(c,u,t2,z)
        A._maj_erase(c,b,y,t1,t2,tp2)
        A._sum_into(c,b,t1,y)
        A._maj_erase(c,a,x,None,t1,tp1)
        A._sum_into(c,a,None,x)
        c.flip(tgt)
    c.install(start,inv)
regular=folded.plus
def issue(q):
    c=Tape(q);c.alloc(7) # P19 + v7 + k3
    if q==35:
        text=inspect.getsource(folded.last_word)
        assert text.count('    from stream import splice')==text.count('    c.cx(s,v);c.cx(y,b)')==1
        text=text.replace('    from stream import splice','    c.xor(y,s,ONE);c.and_erase(A,B,y)\n    from stream import splice')
        text=text.replace('    c.cx(s,v);c.cx(y,b)','    c.reclaim([y]);c.and_compute(A,B,y);c.xor(y,s,ONE)\n    c.cx(s,v);c.cx(y,b)')
        exec(compile(text,'r2_last_word','exec'),folded.__dict__)
        folded.rebuild=rec4;folded.plus=small_add
    target=folded.h1(c,list(range(19)))
    f=c.ops[:];b=c.rev(f);sm=c.summary()
    c.ops=f+b
    lines=K.kmx_text(c,list(range(22))).splitlines()[23:]
    c.ops=f;fw=K.kmx_text(c,list(range(22))).splitlines()[23:]
    assert lines[:len(fw)]==fw
    return c,lines,target,len(fw),sm
def checkwords(out,lines,tgt,cut,q):
    # Every physically reachable P, including all small-input recodings.
    # A sign-preserving word alone is insufficient for the lift's care set.
    pp=np.arange(-(1<<18),1<<18,dtype=I)
    u=2*pp+folded.correction()[(pp>>7)+2048]
    take=np.unpackbits(np.fromfile(HERE/'r2_P.bin',dtype=np.uint8),bitorder='little')[pp&524287].astype(bool)
    assert np.all(((u^pp)>=0)[take]) and take.sum()==load(HERE/'r2_care.json')['reachable']
    pp=pp[take];u=u[take]
    # The first 19 physical wires are p, and idle data have no operation.
    assert not any(set(z[1][:1 if z[0]=='HMR' else len(z[1])])&set(range(19,29)) for z in map(parse,lines))
    program0=program(lines)
    out.update(symbolic=symbolic_stats(program0),n_signed=len(pp),price=sum(x[-1]+x[-2] for x in out['stages']))
    for i in range(0,len(pp),32768):
        chunk=pp[i:i+32768]
        z=words(chunk,19)+[0]*(q-19)
        one=(1<<len(chunk))-1
        for g,d,b in program0[0][:cut]:
            if g in DATA:
                assert b is None
                opdata(g,d,z,one)
            if g=='HMR':z[d[0]]=0
        assert [z[j] for j in tgt]==words(u[i:i+32768],20)
        assert not any(r for j,r in enumerate(z) if j not in tgt)
        assert not np.any(run(program0,chunk&524287))
    out['mismatches']=out['residuals']=0
if __name__=='__main__':
    docs={}
    for q in (36,35):
        c,lines,t,cut,sm=issue(q);print(q,sm,len(lines),t,flush=True)
        s=docs[q]=dict(stages=sm,peak=c.peak,target=t,forward_lines=cut)
        checkwords(s,lines,t,cut,q)
        print('pass',q,s['price'],s['n_signed'],s['symbolic']['measurements'],flush=True)
    report('ho',docs,[HERE/'r2_sign.py',HERE/'lift.py',LS/'folded.py',LS/'residue.py',LS/'core.py',HERE/'r2_P.bin'])
