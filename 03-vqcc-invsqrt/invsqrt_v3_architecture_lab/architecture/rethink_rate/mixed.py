"""Hybrid simulation at the two remaining cuts on the actual Q36 wires."""
from window import *

class Mixed:
    def __init__(self,p,u,groups,m=4):
        assert p==u[1:]
        self.m=m
        free=sorted(set(range(36))-set(p+u[:1]+w.V+w.F0[:3]))
        assert len(free)==6
        wires=dict(enumerate(p));wires[29]=u[0]
        wires.update(dict(enumerate(free,30)))
        self.u=u;self.ext=u+[free[0]]
        self.low=u[:m];self.t=p[6:]
        self.free=free
        off=1+max(o[2] for group in groups for o in group if o[0]=='HMR')
        c,_,pu,cut=low_kernel(m=m)
        assert [wires[i]for i in pu]==u
        def remap(ops):
            for op in ops:
                g=op[0]
                if g in ('BBEG','BEND'):continue
                k=dict(CX=2,X=1,Z=1,CCX=3,ANDE=3,ANDC=3,HMR=1)[g]
                yield (g,*[wires[i] for i in op[1:1+k]],*[a+off if a is not None else a for a in op[k+1:]])
        self.f,self.g=map(list,(remap(c.ops[:cut]),remap(c.ops[cut:])))
        self.h,self.i=map(list,(remap(c.rev(c.ops[cut:])),remap(c.rev(c.ops[:cut]))))
        self.price=sum(c.toffolis_exp(v) for v in (self.f,self.g,self.h,self.i))
        self.tabs=lift_table(m)[0]
        tv=np.arange(-4096,4096,dtype=np.int64)
        self.E=W-1024+sum(split(tv))
        self.roll=[('SWAP',self.ext[i],self.ext[i+1]) for i in range(m,20)]
    def error(self,s,sign):
        x=s.get_word(self.low);t=s.get_word(self.t,True)
        s.set_word(self.low,x+sign*self.E[t+4096])
    def transfer(self,s,forward):
        w0=s.get_word(self.ext)
        for b in (range(20,self.m-1,-1) if forward else range(self.m,21)):
            toggle=self.tabs[20-b][controls(w0,b)]
            assert (toggle<2).all()
            w0^=toggle.astype(np.int64)<<b
        s.set_word(self.ext,w0)
    def forward(self,s):
        assert not s.q[self.free].any()
        s.run(self.f);self.error(s,+1);s.run(self.g)
        self.transfer(s,True);s.run(self.roll)
        assert not s.q[self.free].any()
    def reverse(self,s):
        s.run(self.roll[::-1]);self.transfer(s,False)
        s.run(self.h);self.error(s,-1);s.run(self.i)
        assert not s.q[self.free+[self.u[0]]].any()
if __name__=='__main__':
    quick='--quick' in sys.argv
    out=replay(8192 if quick else N,Mixed)
    print(out['checked'],out['margin'],out['available'],flush=True)
    if not quick:save('mixed.json',out)
