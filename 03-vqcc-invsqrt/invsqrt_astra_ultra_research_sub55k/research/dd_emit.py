# SPDX-License-Identifier: Apache-2.0
"""Full Q36 DD7 on the former #64 branch. Includes arithmetic, physical k,
direct normalizer phase, supports, classifier clean-up and all inverse rows."""
from common import *
sys.path.insert(0,str(BASE/'work/cube3'))
from core import Tape,K,ONE,NW,plus
import scale,endpoint,bm,idle,front
from scale import _fi_from_masks,_solve_post_q2,cols,projection,project,drop
from numeric import M,main
from router import observable
from logic import factors
from prefix import solve
from dd_code import import_kernels,mark,info,golden,rawsmall,word,turn,pack
from angle_lp import subset_sum
from two_clean import add
import truth_compiler as TF
import kickmix as km
from fractions import Fraction
def rd(k):return json.loads((BASE/'receipts'/(k+'.json')).read_text())
def select(c,X,op,ig):
    flag,delta,keys=op;wire=ig[flag]
    def begin():
        v=[]
        for key in keys:
            t=c.alloc()[0];v.append(t)
            c.xor(t,ONE if key&1 else None,*[w for j,w in enumerate(X) if key>>(j+1)&1])
        return v
    start=len(c.ops);p=begin();anc=p[:];t=wire
    if len(p)==2:t=c.and_compute(p[0],p[1]);anc.append(t)
    if p:
        t=c.and_compute(wire,p[0] if len(p)==1 else t);anc.append(t)
    undo=c.mirror(c.ops[start:])
    for j,w in enumerate(X):
        if delta>>j&1:c.cx(t,w)
    c.ops.extend(undo);c.free_(anc)
def designate(c,D,v,ops,g,i,undo=False):
    c.cx(i,g)
    if not undo:c.zp(g,1<<62)
    for op in (reversed(ops)if undo else ops):select(c,D+v,op,{8:i,9:g})
    c.cx(i,g)
def saturate(c,F,D,v,config):
    a,b,d,g=F
    start=len(c.ops);c.tag('DD_SCALE')
    marks=config['translation']['code'];p=config['selectors']
    c.low_debt=c.bit();c.scale_debt=c.bit()
    c.x(a);i=c.and_compute(a,g);c.x(a)
    c.cx(i,a);c.cx(g,b);c.cx(g,d)
    designate(c,D,v,marks,g,i)
    mg,mi=c.hmr(g),c.hmr(i);c.free_([g,i])
    def undo():
        c.reclaim([g]);X=D+v
        e=scale.and3(c,F[:3])
        tg=project(c,X,p['pre_g']);c.and_compute(e,tg,g);drop(c,X,p['pre_g'],tg)
        c.ops.append(('HMR',e,c.fold_e_phase));c.free_([e])
        ti=project(c,X,p['pre_i']);ir=c.and_compute(g,ti);drop(c,X,p['pre_i'],ti)
        c.z(g,mg);c.z(ir,mi);c.z(g,c.scale_debt)
        designate(c,D,v,marks,g,ir,True)
        c.cx(ir,a);c.cx(g,b);c.cx(g,d)
        c.z(a,c.low_debt)
        c.x(a);c.and_erase(a,g,ir);c.x(a)
    c.install(start,undo)
    return F[:3]
def setup(cfg,h):
    q,k,D,p,u,y,r=mark(h,info('G14_6_-5_1_1_0'))[1]
    b=cols(y,25)+cols(q-128,3)+cols(r,2);p0=cfg['selectors']
    f0,L=p0['post'];t0=_fi_from_masks(30,f0);t1=_solve_post_q2(b,t0[1],(k>=8).astype(I),L)
    scale.specs=lambda *a:(None,(t0,t1),[p0['post_i']])
    idle.TAPS={}
    def values(x):
        q0,k0,z=rawsmall(x);early=x<=63
        z[early]=D[x[early]-1]
        from dd_code import signed
        p0,ov=signed(q0,z,1,9,True);assert not ov
        u0=2*p0+h[(p0>>7)+2048];y0,r0=main(q0,u0)
        return k0,q0,p0,u0,y0,r0
    return values,verifiers(cfg,h,p)
def verifiers(cfg,h,smallp):
    dt=np.dtype([('q','<i4'),('k','<i4'),('D','<i4'),('P','<i4'),('oct','<i1')])
    P0=np.memmap(BASE/'scratch/dd64.bin',mode='r',dtype=dt,shape=(N,))
    assert sha(BASE/'scratch/dd64.bin')==rd('dd64_source')['sha256']
    P=np.unique(np.r_[P0['P'][63:],smallp[:63]]).astype(I)
    T=P>>7;U0=2*P+h[T+2048]
    C=(U0>>8)-T;R=U0>>8
    assert min(C)>=-1 and max(C)<=12 and not np.any((P^U0)<0)
    # Both sides of the lift share the same unsigned 5-bit correction word.
    def table(masks,vals):
        kv=np.unique((masks<<4)|(vals&15))
        tab={int(k>>4):int(k&15)for k in kv}
        assert len(kv)==len(tab)
        return tab
    both=np.r_[T,R];m=both^(both>>20)
    lift=table(((m>>7)<<2)|(np.r_[C,C]&3),(np.r_[C,C]>>2)&7)
    recover=table(((R^(R>>20))>>5)<<2|((U0>>7)&1)<<1|(C&1),(C>>1)&1)
    return lift,recover
def cubic():
    out={}
    for i in range(64):
        z=Fraction(2*i+1-64,1<<14)
        # Top signed code is rotated by half a period.
        C=round((1<<28)*(Fraction(5,3)*z**3+Fraction(35,12)*z**4))-5
        out[i^32]=3*C+7
    return out
def orient(c,T,depth):
    vs=T[-1-depth:-1]
    for u in vs:c.cx(T[-1],u)
    return vs
def lift(c,T,L,carry,v,tables):
    c.tag('DD_LIFT')
    high=c.alloc(3)
    def generate():
        b=orient(c,T,4)
        TF.emit(c,carry+b,high,tables[0],v)
        orient(c,T,4)
    generate()
    add(c,carry+high+[high[-1]]*6,T[:-1])
    pos=len(c.ops)
    m=[c.hmr(j)for j in high]
    def restore():
        generate()
        for w,bit in zip(high,m):c.z(w,bit)
    c.install(pos,restore);c.free_(high)
    a,b=carry;c.cx(T[0],a)
    c.tag('DD_RECOVER')
    def repair():
        X=orient(c,T,6)
        c.cx(T[0],a)
        TF.emit(c,[a,L[-1]]+X,[b],tables[1],v,trials=500)
        c.cx(T[0],a)
        orient(c,T,6)
    c.erase_later(b,repair)
    return [a]+L+T
def adjust_hi(c,T,acc,v,table):
    # Signed high word ranges from -11 to +8.
    for j in range(5):
        h=c.alloc()[0];start=len(c.ops)
        TF.emit(c,T[-6:],[h],{k:(z>>(j+3))&1 for k,z in table.items()},v)
        back=c.mirror(c.ops[start:])
        if j==4:c.flip(acc[j:])
        plus(c,[h],acc[j:])
        if j==4:c.flip(acc[j:])
        c.ops.extend(back);c.free_([h])
def rows(c,T,word,short=False):
    # Q = 2 + sum_j (s xor z_j) 2^(13-j) - sum_{i>=2,j>i}(z_i xor z_j) 2^(14-i-j)
    # Terms above the 12-bit window vanish modulo 4096.
    for i in range(6,0,-1):
        up=min(12,14-i)
        for shift in range(2):
            lo=14-i-up+shift
            if lo>=len(word):continue
            bits=[T[12-j]for j in range(up,i,-1)][:len(word)-lo]
            for w in bits:c.cx(T[12-i],w)
            target=word[lo:]
            if i>=2:c.flip(target)
            if short:NW.game_add(c,bits,target,None,{},len(c.free))
            else:add(c,bits,target)
            if i>=2:c.flip(target)
            for w in bits:c.cx(T[12-i],w)
def ho(c,P,v,tables):
    T=P[7:];L=P[:7]
    carry=c.alloc(2);acc=L+carry
    c.tag('DD_SMALL')
    ct=cubic()
    adjust_hi(c,T,acc,v,ct)
    low=c.alloc(3)
    def calc():TF.emit(c,T[-6:],low,{j:g&7 for j,g in ct.items()},v)
    calc()
    c.tag('DD_XOR_ROWS')
    rows(c,T,low+acc)
    pos=len(c.ops);marks=[c.hmr(w)for w in low]
    def replay():
        calc();rows(c,T,low,True)
        for w,m in zip(low,marks):c.z(w,m)
    c.install(pos,replay);c.free_(low)
    return lift(c,T,L,carry,v,tables)
def assemble(mode=0):
    cfg=rd('dd7code');h=golden(14,6,-5,1)
    values,tables=setup(cfg,h)
    d1,d2=import_kernels();c=Tape(36);c.variant='root'
    F,r,v=front.front_start(c)
    D=d1(c,r,v)
    F=saturate(c,F,D,v,cfg);P=d2(c,D,v)
    begin=len(c.ops)
    U0=ho(c,P,v,tables)
    after=len(c.ops)
    coeff=dict(angles=[(1<<(28+j))+a for j,a in enumerate(cfg['numeric']['fit']['mods'])],mode=4,mask=[False]*33,add_t=False)
    reg,finish=bm.mainstage(c,U0,v,F,coeff)
    undo=c.rev(c.ops);out=endpoint.endpoint(c,F,v,reg,coeff);finish()
    stats=c.summary()
    c.audit_chunks=[]
    for s,t in zip(c.tags,c.tags[1:]):
        c.audit_chunks.append((s[1],s[0],t[0],c.rev(c.ops[s[0]:t[0]])))
    c.audit_endpoint=c.tags[-1][0],len(c.ops)
    c.ops.extend(undo)
    return c,dict(expected=c.toffolis_exp(),Q=c.peak,stages=stats,END=out),values,(P,U0,begin,after)
def run(quick=False,receipt='dd64_q36_v1'):
    c,packinfo,values,signals=assemble()
    P,U0,a,b=signals
    print(packinfo,flush=True)
    ops=K.kmx_text(c,list(range(22)));g=km.Circuit(ops);mods=np.array(rd('dd7code')['numeric']['fit']['mods'],I)
    def expected(x):
        k,q,p,u,y,r=values(x)
        W=observable(y,k).astype(U)
        octant=(x==1)*7+(x==2)*4+(x==3)*3
        return (W<<28)+(octant.astype(U)<<61)+subset_sum(W,mods).astype(U)
    x=np.unique(np.r_[np.arange(1,1024),np.random.default_rng(625).integers(1,N+1,17000),N,844,835])
    sim=K.Sim(len(x),36,seed=777);sim.set_word(range(22),x);sim.fire=[]
    k,q,p,u,y,r=values(x);sim.run(c.ops[:a])
    assert np.array_equal(sim.get_word(P,True),p)
    sim.run(c.ops[a:b]);got=sim.get_word(U0,True)
    if not np.array_equal(got,u):
        idx=np.flatnonzero(got!=u)
        print('bad HO',len(idx),np.column_stack([x[idx],p[idx]>>7,u[idx],got[idx],got[idx]-u[idx]])[:10])
        raise AssertionError('high-order discrepancy')
    sim.run(c.ops[b:])
    # NORM supplies the explicit half turn on x=2 and 3.
    expected_sign=(x==2)|(x==3)
    if sim.q[22:].any() or np.any(sim.sign!=expected_sign) or not np.array_equal(sim.get_word(range(22),False),x):
        trouble=sim.q[22:].any(axis=0)|(sim.sign!=expected_sign)|(sim.get_word(range(22),False)!=x)
        print('bad',sim.q[22:].sum(),sim.sign.sum(),np.sum(sim.get_word(range(22),False)!=x),x[trouble][:12],flush=True)
        probes=x[trouble][:48]
        s=K.Sim(len(probes),36,seed=777);s.set_word(range(22),probes);s.fire=[]
        states=[]
        for key,a0,b0,rev in c.audit_chunks:
            states.append(s.q.copy())
            s.run(c.ops[a0:b0])
        s.run(c.ops[slice(*c.audit_endpoint)])
        for (key,a0,b0,rev),st in zip(reversed(c.audit_chunks),reversed(states)):
            s.run(rev)
            print(key,'diff',np.flatnonzero(np.any(s.q!=st,axis=1)).tolist(),'phase',s.sign.sum())
        raise AssertionError('bad inverse')
    print('sample',len(x),'clean',len(g),check_rss(),flush=True)
    if quick:return
    measured=native(g,expected=expected)
    write(receipt,dict(measured=measured,emitter=packinfo,kmx_sha256=digest(ops.encode()),model='G14_6_-5_1_1_0',emitter_sha=sha(Path(__file__))))
    assert measured['status']=='PASS'
if __name__=='__main__':run('quick'in sys.argv)
