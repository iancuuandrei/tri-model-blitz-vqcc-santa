# SPDX-License-Identifier: Apache-2.0
"""Stream leading slots before the last two full rows. Each shifted
observation is split into its disjoint wrapped and unwrapped pulses."""
from core import *
import router,endpoint,scale,mainstage
from functions import fill
import json

def decoder(c,signals):
    # The saturated class contains exactly x=1..255. Only use the program
    # already emitted from formulas, never any external circuit.
    x=np.arange(1,256,dtype=np.int64)
    s=K.Sim(len(x),c.cap)
    s.set_word(range(22),x)
    s.run(c.ops)
    post=[s.q[i].astype(np.int64) for i in signals]
    k=scale.frontend(x)[0]
    U=(k>=8)&(k!=9);V=(k>=8)&(k!=10)
    p1=scale.synth(post,(k>=8).astype(int))
    p2=[scale.synth([a[:63] for a in post],b[:63].astype(int)) for b in (U,V)]
    print("decoder products", [len(p[0]) for p in [p1]+p2],flush=True)
    return signals,p1,p2

class Stream:
    def __init__(self,coef,ops,first=19):
        # y[19..25] shifts by at most ten bits. At row t, y[t+7] has
        # just stabilized. The whole six-digit variable group plus the
        # implicit leading one is ready after t=2.
        self.cut=first-17
        self.first=first
        self.coef=coef
        self.ops=ops
        self.record={}
    def emit(self,c,v,reg):
        a=len(c.ops)
        word,small,close=router.high(c,reg,v,self.ops)
        flags,revert=router.recover(c,self.F,word,small,reg[:2],
                decoder(c,word+small+reg[:2]))
        if len(c.free)==1:
            self.short_head(c,flags,word,reg[:2])
        else:
            one,t=c.alloc(2)
            c.x(one)
            W=word+[one]
            undo=router.reflect(c,flags,W)
            W=W[-5:]+W[:-5]
            for j in range(self.first,26):
                router.turn(c,W[j],j,self.coef)
            bias=1<<62
            for j in range(10):
                w=W[j]
                if j<9:
                    endpoint.feature(c,flags,w,t,j,reg[:2])
                    _,neg=router.power(self.coef,j+26)
                    hi=abs(router.power(self.coef,j+26)[0])
                else:
                    c.ccx(flags[1],flags[3],t)
                    hi,neg=1<<63,False
                lo=self.coef['angles'][j]
                c.zp(t,hi+lo)
                if neg:bias-=hi
                if j<9:endpoint.erase_token(c,flags,w,t,j)
                else:
                    m=c.hmr(t);c.cz(flags[1],flags[3],m)
            c.ops.extend(undo)
            c.zp(one,bias)
            c.x(one);c.free_([one,t])
        revert()
        close()
        self.record=dict(start=a,end=len(c.ops),first_slot=self.first,cut=self.cut,
                         measured=[w[1] for w in c.ops[a:] if w[0]=='HMR'],
                         charge=c.toffolis_exp(c.ops[a:]))
        # Closed phase gadget. Its rotations and measurement payments are
        # emitted once. The reverse row never repeats the phase.
        c.install(a,lambda:None)
    def short_head(self,c,flags,word,rest):
        undo=router.reflect(c,flags,word)
        W=word[-5:]+word[:-5]
        for j in range(self.first,25):router.turn(c,W[j],j,self.coef)
        t=c.alloc()[0]
        bias=1<<62
        for j in range(11):
            a=len(c.ops)
            pos=j%10
            fill(c,t,flags+[W[pos],W[pos+1]],router.feature_tab(pos,'top' if j==10 else 'high'),rest+W[12:19])
            inv=c.mirror(c.ops[a:])
            if j==10:router.turn(c,t,25,self.coef)
            else:
                hi,neg=router.power(self.coef,j+26) if j<9 else (1<<63,False)
                if neg:bias+=hi
                c.zp(t,abs(hi)+self.coef['angles'][j])
            c.ops.extend(inv)
        c.x(t);c.zp(t,bias);c.x(t)
        c.free_([t])
        c.ops.extend(undo)

    def low(self,c,reg,v):
        c.flip(reg[2:])
        word=reg[2:]
        signals=word+v+reg[:2]
        if len(c.free)==1:signals.remove(word[-1])
        flags,close=router.recover(c,self.F,word,v,reg[:2],decoder(c,signals))
        undo=router.reflect(c,flags,word)
        W=word[-5:]+word[:-5]
        t=c.alloc()[0] if c.free else None
        for j in range(self.first):
            if j>=10:router.turn(c,W[j],j,self.coef);continue
            if t is None:
                from compact_phase import single_threshold
                single_threshold(c,flags,W[j],j,self.coef,v)
                continue
            tab=tuple(int(k<=j and d) if k<11 else -1 for d in (0,1) for k in range(16))
            a=len(c.ops)
            fill(c,t,flags+[W[j]],tab,v)
            back=c.mirror(c.ops[a:])
            router.turn(c,t,j,self.coef)
            c.ops.extend(back)
        if t is not None:c.free_([t])
        c.ops.extend(undo)
        close()
        c.flip(reg[2:])
        return self.record

if __name__=='__main__':
    from compile import compile_one
    for q in list(map(int,sys.argv[1:])) or [35,34]:
        cfg=json.loads((ROOT/f'analysis/stream_layouts.json').read_text())[str(q)]
        s=cfg['bm'][1]
        cut=Stream(json.loads((ROOT/'analysis/oriented135.json').read_text()),cfg['ops'])
        cfg['bm']=[q-11,s,s]
        cfg.pop('estimated_backend',None)
        cfg['stream']=dict(cut=cut.cut,first=cut.first)
        compile_one(q,'early'+str(q),cfg,cut)

