"""Independent packed data and sign checks of isolated DD and MAIN suffixes.
One deterministic sampled HMR plan per x. No files outside scripts_astra.
"""
from r2_fuse import *
import random
sys.path.insert(0,str(DD))
from core import Tape,ONE,row
import front
from r2_encoder import modes
def bits(x):return int.from_bytes(np.packbits(x.astype('uint8'),bitorder='little'),'little')
class Sim:
    def __init__(self,n,Q,rng):
        self.M=(1<<n)-1;self.n=n;self.q=[0]*Q;self.b={None:self.M};self.rng=rng;self.sign=0
    def load(self,w,x):
        for j,i in enumerate(w):self.q[i]=bits((x>>j)&1)
    def test(self,w,x):
        for j,i in enumerate(w):assert self.q[i]==bits((x>>j)&1),(i,j)
    def run(self,ops):
        q=self.q;b=self.b;M=self.M
        for op in ops:
            g=op[0]
            if g=='X':q[op[1]]^=b[op[2]]
            elif g=='CX':q[op[2]]^=q[op[1]]&b[op[3]]
            elif g=='CCX':q[op[3]]^=q[op[1]]&q[op[2]]
            elif g=='SWAP':q[op[1]],q[op[2]]=q[op[2]],q[op[1]]
            elif g=='CSWAP':
                _,c,i,j=op
                t=(q[i]^q[j])&q[c];q[i]^=t;q[j]^=t
            elif g=='Z':self.sign^=q[op[1]]&b[op[2]]
            elif g=='CZ':self.sign^=q[op[1]]&q[op[2]]&b[op[3]]
            elif g=='CCZ':self.sign^=q[op[1]]&q[op[2]]&q[op[3]]
            elif g=='NEG':self.sign^=b[op[1]]
            elif g=='HMR':
                x=self.rng.getrandbits(self.n);b[op[2]]=x;self.sign^=x&q[op[1]];q[op[1]]=0
            elif g=='CREDIT':
                _,i,l,h=op;self.sign^=q[i]&b[l];b[l]&=M^b[h]
            elif g in ['ANDC','ANDE','CANDC','CANDE']:
                t=q[op[1]]&q[op[2]]
                if g[0]=='C':t&=b[op[4]]
                assert q[op[3]]==(t if g.endswith('E') else 0)
                q[op[3]]^=t
            else:assert g in ('BBEG','BEND','CBEG','CEND')
def checkfront(m):
    Q=34;c=Tape(Q);F,v,P=front.emit(c,m,neg=1,rule=0,f1=5,f2=2)
    inv=c.rev(c.ops)
    data=load(f'd{m}');rng=random.Random(9217+m)
    for x in chunks():
        I=idx(x);z=data[I]
        sim=Sim(len(x),Q,rng);sim.load(range(22),x);orig=sim.q.copy()
        sim.run(c.ops);sim.test(F,main_k(x,None));sim.test(v,z['d']>>1);sim.test(P,z['p'])
        assert not any(sim.q[u] for u in c.free)
        sim.run(inv);assert not sim.sign and sim.q==orig
    return dict(n=N,Q=Q,mean=c.toffolis_exp()+c.toffolis_exp(inv),stages=c.summary(),prefix_input_and_sign_bad=0)
def mainblock(m,s,ks,sh,Q,rule):
    c=Tape(Q);w=s+m+3;v=list(range(m));reg=list(range(m,m+w))
    c.alloc(m+w+ks-22)
    div=[ONE]+v+[ONE]
    c.tag('EXACT')
    for t in range(s-1,-sh-1,-1):
        if t==-1:c.tag('TAIL')
        b=t+m+3
        sig=reg[b]
        if t>=0:row(c,sig,div,reg[t:b])
        else:
            if t==-1:ref=sig
            front.tail(c,sig,div,reg[:b],-t,ref,0 if rule=='a' and t>=-2 else 9)
    return c,v,reg
def verify_one(item,s,Q,stages=True):
    cfg=item['config'];tag=cfg['tag'];m=int(tag[1]);L=cfg['L'];ps=cfg['ps'];R,pn,ro=SPECS[L];amp=cfg['amp'];B=3**L
    a,b,sh,ro=scale(tag,L);sh-=amp
    assert (tag=='c7' or (cfg['raw_k'] and not cfg['gray'])) and cfg['late'] and cfg['f']==0 and amp==1
    ks=(3 if tag=='c7' else 4)-ps
    K=((1<<27)*B>>pn)<<amp
    c,v,reg=mainblock(m,s,ks,sh,Q,cfg['rule']);inv=c.rev(c.ops)
    angles=np.array(item['angles'],np.int64)
    inp=load(tag);tr=load('truth');rng=random.Random(7227+m+L)
    C=Counter();Llo=sh+s;rho=m+2-sh
    state=[np.zeros(1<<(m+j),np.int8) for j in range(1,13)]
    lut=np.zeros((B,1<<L),np.int64)
    for q in range(B):
        for j,t in enumerate(modes(q,L)):
            for sub in range(1<<L):
                b1=(sub>>(L-1-j))&1
                aa,bb=(b1,b1) if t==0 else (int(t<0),int(t>0))
                lut[q,sub]|=(aa+2*bb)<<(2*j)
    for x in chunks():
        I=idx(x);z=inp[I];k=main_k(x,tag)
        d=z['d'].astype(np.int64)
        M=pack(z['u'].astype(np.int64)+cfg.get('bias',0),tag,k,L,ps,'center',amp,True)
        if tag=='c7':
            high=(k>=4).astype(np.int64)
            M=2*((9*((1<<27)+z['u'].astype(np.int64))+cfg['b8']-4*high)//8)+high
        D=d<<s;H=(K+(D>>1))//D
        if cfg.get('clip'):
            assert s==cfg['clip']
            changed=M>=(H+1)*D
            M[changed]-=1<<ps
            C['clip_count']+=int(changed.sum())
        rr=M-H*D
        assert np.all(abs(rr)<D)
        S=(rr<0).astype(np.int64)
        r=rr;lo=0;rest=0
        for t in range(s-1,-sh-1,-1):
            sn=(r<0).astype(np.int64)
            if t>=0:term=d<<t
            else:
                j=-t
                bit=(sn if j==1 else 1-sn) if cfg['rule']=='a' and j<=2 else (d>>(j-1))&1
                term=(d>>j)+bit
                rest+=(1-2*sn)*term
            real=r-(1-2*sn)*term
            r=sg(real,m+3+t)
            C['wrap']+=int(np.sum(real!=r))
            lo=(lo<<1)+(r>=0)
        # use the sign before t=0 from the stored quotient, not the pre-MAIN word
        s0=(~lo>>(sh+1))&1
        decoded=((r+rest)+(1-2*s0)*d+2*d)&((1<<ps)-1)
        assert np.all(decoded==((np.minimum(k,7) if tag=='c7' else k)>>(3-ps)&((1<<ps)-1)))
        Y2=((H-S)<<Llo)+lo
        if stages:
            sim=Sim(len(x),Q,rng);sim.load(v,d>>1);sim.load(reg,rr)
            spare=range(m+len(reg),m+len(reg)+ks)
            sim.load(spare,(np.minimum(k,7)&3) if tag=='c7' else (k&((1<<(3-ps))-1))|((k>>3)<<(3-ps)))
            orig=sim.q.copy();sim.run(c.ops)
            sim.test(reg[:rho],r);sim.test(reg[rho:-1],~Y2)
            # Top wire is S. H parity is not part of this sign.
            assert sim.q[reg[-1]]==bits(S)
            sim.run(inv);assert sim.q==orig and sim.sign==0
        for j,A in enumerate(state,1):
            key=(((d>>1)&((1<<m)-1))<<j)+(lo>>(Llo-j))
            np.bitwise_or.at(A,key,(1<<S).astype(np.int8))
        g=(lo>>(Llo-2))&3
        C['quarter_errors']+=int(np.sum(S!=((2*g-3+8*H)*D>8*K)))
        W=((Y2<<k)+1)>>1
        qt=W>>(R-L)
        J=(qt+B//2)//B
        if tag=='c7' and x[0]==1:J[:3]+=[6,4,3]
        fine=(W>>L)&((1<<(R-2*L))-1)
        mask=(fine<<(2*L))+lut[qt%B,W&((1<<L)-1)]
        out=(J<<61).astype(np.uint64)
        for j,angle in enumerate(angles):out+=np.where((mask>>j)&1,angle,0).astype(np.uint64)
        err=np.abs((out-tr[I,0].view(np.uint64)).view(np.int64))
        sl=tr[I,1]-err
        C['bad']+=int(np.sum(sl<0))
        if sl.min()<C.get('margin',2**64):C['margin']=int(sl.min());C['margin_x']=int(x[sl.argmin()])
        C['Jodd']+=int(np.sum(J&1));C['n']+=len(x)
    assert C['margin']==item['results']['fit']['margin']
    C['sign_conflicts']=[int(np.sum(t==3)) for t in state]
    return dict(checks=C,Q=Q,ks=ks,s=s,sh=sh,F=len(reg),clean=len(c.free),products=c.toffolis_exp()+c.toffolis_exp(inv),stages=c.summary(),peak=peak())
if __name__=='__main__':
    out={}
    if 'champ' in sys.argv:
        item=json.loads(Path('r2_chassistune.json').read_text())['16']
        for s in (13,14):
            try:case=verify_one(item,s,35)
            except AssertionError:
                if s==14:raise
                print('s13 failed, checking s14',flush=True)
                continue
            print(case,flush=True)
            save('champ_replay',case)
            break
    if 'front' in sys.argv:
        for i in [4,5,6]:
            out[str(i)]=checkfront(i)
            print(i,out[str(i)],peak(),flush=True)
        save('front_replay',out)
    if 'repair' in sys.argv:
        data=json.loads(Path('r2_repair.json').read_text())
        out={}
        for name,Q in [('d6L2p2b-1',34),('d6L2p1b-1',35),('d6L2p1b-1',34)]:
            case=verify_one(data[name],15,Q)
            print(name,case,flush=True)
            out[name+'Q'+str(Q)]=case
            save('repair_replay',out)
    if 'suffix' in sys.argv:
        out={}
        data=json.loads(Path('r2_amp.json').read_text())
        for name,s,Q in [('d5L2p1',17,34),('d5L2p2',17,34),('d6L2p1',16,35),('d6L2p2',16,34),
                         ('d5L3p1',18,35),('d5L3p2',18,34),('d6L3p2',16,34),('d4L2p2',19,34),('d4L3p2',19,34),
                         ('a6L4p1b-1',15,35),('a6L4p2b-2',15,34)]:
            out[name]=verify_one(data[name],s,Q)
            print(name,out[name],flush=True)
            save('suffix_replay',out)
