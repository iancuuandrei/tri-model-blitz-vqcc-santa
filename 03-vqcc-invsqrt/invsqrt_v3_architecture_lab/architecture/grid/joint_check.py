"""One simulator and one classical bit namespace. Only the last fifteen
grid updates and their inverse are integer operations. The first update,
all phase gates, the scale logic and both surrounding halves are gates.
"""
from first import *
from validate import invert

def join(ops,off):
    fields={'HMR':(2,), 'INV':(1,), 'PUSH':(1,), 'CREDIT':(2,3),'BST0':(1,2),
         'CANDC':(4,),'CANDE':(4,),'X':(2,), 'CX':(3,), 'Z':(2,),
         'CZ':(3,), 'CCZ':(4,), 'ZP':(3,), 'NEG':(1,)}
    for t in ops:
        if t[0] in ('BBEG','BEND'):continue
        v=list(t)
        for k in fields.get(t[0],()):
            if k<len(v) and v[k] is not None:v[k]+=off
        yield tuple(v)

class Bridge:
    def __init__(self,ext,shifted):
        self.shift=shifted
        self.T=mid.theta if shifted else threshold
        c,self.flag=first('shift' if shifted else 'forest',2)
        assert self.flag>=27
        self.fw=list(join(c.ops,ext[0].nbits))
        self.rv=list(join(c.rev(c.ops),ext[0].nbits))
        self.f=c.toffolis_exp(self.fw);self.b=c.toffolis_exp(self.rv)
        self.spare=c.free
        self.lows=np.full(16,1<<30,dtype=np.int64)
        self.highs=-self.lows
    def mark(self,i,r):
        self.lows[i]=min(self.lows[i],r.min())
        self.highs[i]=max(self.highs[i],r.max())
    def forward(self,sim,d,g):
        sim.run(self.fw)
        r=sim.get_word(G,True)
        a=1-2*sim.get_word([self.flag])
        assert np.array_equal(a>0,(g<0) if self.shift else (g<=0))
        p=a<<17
        t=self.T(p,d)
        assert np.array_equal(r,t-g) and not sim.q[self.spare].any()
        sim.set_word([self.flag],0)
        self.mark(0,r)
        for j in range(16,1,-1):
            p=p+(np.where(r>=0,1,-1)<<j)
            v=self.T(p,d);r=r+v-t;t=v
            self.mark(17-j,r)
        assert r.min()>=-1 and r.max()<=0
        return (p>>2)+r
    def backward(self,sim,d,h):
        r=(h&1)-1
        p=(h-r)<<2
        t=self.T(p,d)
        code=h+(1<<16)
        for j in range(2,17):
            a=2*((code>>(j-1))&1)-1
            p=p-(a<<j)
            tn=self.T(p,d)
            r=r+tn-t;t=tn
            assert np.array_equal(a>0,r>=0)
        assert np.all(abs(p)==1<<17)
        sim.set_word(G,r)
        sim.set_word([self.flag],p<0)
        sim.run(self.rv)

def run(shifted,last=N):
    ext=exterior(2,2,True,shifted)
    bridge=Bridge(ext,shifted)
    h=hashlib.sha256();z=hashlib.sha256()
    margin=2**63;ratio=0.
    for x in batches(last):
        ang,w=hybrid(x,ext,2,2,seed=3007+int(x[0]),bridge=bridge)
        t,tol=reference(x)
        err=abs((ang-t).view(np.int64))
        assert np.all(err<tol)
        slack=tol-err
        if slack.min()<margin:
            margin=int(slack.min());at=int(x[slack.argmin()])
        ratio=max(ratio,float((err/tol).max()))
        h.update(w.astype('<i8').tobytes());z.update(ang.astype('<u8').tobytes())
    ph=settings(2,2,shifted)
    if last==N:
        assert margin==ph['min_slack'] and at==ph['worst_x']
        assert h.hexdigest()==ph['observables_sha256']
    info=dict(inputs=last,grid='1 gated + 15 numerical steps',other_blocks='gates',phase_failures=0,
           data_failures=0,measurement_transcripts_per_input=1,min_slack=margin,worst_x=at,
           max_ratio=ratio,phase_sha256=z.hexdigest(),observables_sha256=h.hexdigest(),
           first_forward=bridge.f,first_reverse=bridge.b,first=bridge.f+bridge.b,
           residue_min=bridge.lows.tolist(),residue_max=bridge.highs.tolist(),**ext[-1])
    info['remaining']=info['limit']-info['first']
    print(shifted,margin,at,ratio,info['remaining'],flush=True)
    return info
if __name__=='__main__':
    for shifted in (True,False):
        save('check_mid.json' if shifted else 'check.json',run(shifted))
