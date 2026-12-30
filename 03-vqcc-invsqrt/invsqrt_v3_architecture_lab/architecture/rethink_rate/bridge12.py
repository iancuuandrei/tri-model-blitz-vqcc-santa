"""One carry across a 12/8 bit split. Verify a concrete increment and
its measurement, including repayment on the inverse traversal. The low
map and the selector are numerical and have no price assigned.
"""
from seams import choose,collision
import outside as out
from handover import rewire
from witness import cube
from kernel import *

def increment(cap):
    c=blank(cap,list(range(31)));c.tag('INCREMENT')
    plus(c,[],list(range(12,20)),cin=30)
    it=c.bit();f=c.ops+[('HMR',30,it)]
    b=[('Z',30,it)]+c.rev(c.ops)
    return c,f,b

def price(cap):
    c,f,b=increment(cap)
    sim=K.Sim(512,cap,seed=900)
    x=np.arange(512)
    sim.set_word(range(12,20),x);sim.set_word([30],x>>8)
    init=sim.q.copy()
    sim.run(f)
    assert np.array_equal(sim.get_word(range(12,20)),(x+(x>>8))&255)
    assert not sim.q[30:].any()
    sim.set_word([30],x>>8)
    sim.run(b)
    assert np.array_equal(init,sim.q) and not sim.sign.any() and not sim.ang.any()
    return dict(cap=cap,peak=c.peak,forward=c.toffolis_exp(f),reverse=c.toffolis_exp(b),
                total=c.toffolis_exp(f)+c.toffolis_exp(b),checked=512,errors=0)

def state(p):
    u=corr(p)
    low=u&4095
    old=(p>>11)&255
    high=(u>>12)&255
    carry=(u>>12)-(p>>11)
    assert np.all((carry==0)|(carry==1))
    return (old<<12)|low,(high<<12)|low,carry

def tables12():
    p=np.arange(-262144,262144,dtype=np.int64)
    x,y,c=state(p)
    assert np.unique(x).size==np.unique(y).size==len(p)
    back=np.full(1<<20,-1,np.int32);back[x]=(p&2047)
    # A single threshold table suffices on BOTH sides of +c. A zero
    # carry has identical addresses before and after the increment.
    lower=np.full(512,-1,np.int64);upper=np.full(512,2048,np.int64)
    for a in (x,y):
        key=((a>>12)<<1)|(a&1);val=(a>>1)&2047
        np.maximum.at(lower,key[c==1],val[c==1])
        np.minimum.at(upper,key[c==0],val[c==0])
    assert np.all(lower<upper)
    return back,lower+1,upper

def select12(a,th):
    return (((a>>1)&2047)<th[((a>>12)<<1)|(a&1)]).astype(np.int64)

class Bridge:
    def __init__(self,p,u,groups):
        assert u[1:]==p
        self.u=u;self.p=p
        spare=sorted(set(range(36))-set(p+u[:1]+w.V+w.F0[:3]))
        self.spare=spare
        self.carry=spare[0]
        self.inv,self.th,_=tables12()
        _,f,b=increment(36)
        remap=u+w.V+w.F0[:3]+spare
        assert sorted(remap)==list(range(36))
        off=1+max(o[2]for g in groups for o in g if o[0]=='HMR')
        self.f=list(rewire(f,remap,off));self.b=list(rewire(b,remap,off))
    def forward(self,s):
        p=s.get_word(self.p,True)
        assert not s.q[self.spare+[self.u[0]]].any()
        s.set_word(self.u[:12],corr(p))
        a=s.get_word(self.u)
        assert np.array_equal(self.inv[a],p&2047)
        s.set_word([self.carry],select12(a,self.th))
        s.run(self.f)
        assert not s.q[self.spare].any()
    def reverse(self,s):
        assert not s.q[self.spare].any()
        s.set_word([self.carry],select12(s.get_word(self.u),self.th))
        s.run(self.b)
        a=s.get_word(self.u)
        assert np.array_equal(select12(a,self.th),s.get_word([self.carry]))
        s.set_word([self.carry],0)
        b=self.inv[a]
        assert (b>=0).all()
        s.set_word(self.u[:12],b.astype(np.int64)<<1)
        assert not s.q[self.spare+[self.u[0]]].any()

def domain(db,old,model):
    p=np.arange(-262144,262144,dtype=np.int64)
    active=np.unique(db['p'].astype(np.int64)^np.maximum(db['k'].astype(np.int64)-7,0))
    x,y,c=state(p)
    inv,th,hi=tables12()
    for a in (x,y):
        assert np.array_equal(select12(a,th),c)
    assert np.array_equal(inv[x]+((x>>12)<<11),p&524287)
    # Verify both directions at actual gate level for the high word.
    g,f,b=increment(35)
    for first in range(0,len(p),32768):
        sl=slice(first,first+32768);s=K.Sim(32768,35,seed=first+4)
        s.set_word(range(20),x[sl])
        s.set_word([30],select12(x[sl],th));before=s.q.copy()
        s.run(f)
        assert np.array_equal(s.get_word(range(20)),y[sl]) and not s.q[30:].any()
        s.set_word([30],select12(y[sl],th));s.run(b)
        assert np.array_equal(before,s.q) and not s.sign.any() and not s.ang.any()
    k1,k2,tag=state(active)
    cert=[]
    for a in (k1,k2):
        tab=np.full(1<<20,2,np.uint8);tab[a]=tag
        cert.append(cube(tab))
    def lower(left,right):
        left=left+[(np.ones_like(active),1)]
        right=right+[(np.ones_like(active),1)]
        a,b,r=rank(left),rank(right),rank(left+right)
        return dict(forward=r-a,reverse=r-b,total=2*r-a-b)
    pieces=[]
    t=active>>6
    for m in range(2,8):
        mask=(1<<m)-1
        high=[(active>>(m-1),20-m)]
        bound_E=lower(high+[((active*2*pow(3,-1,1<<m)-sum(split(t)))&mask,m)],
                      high+[((active*2*pow(3,-1,1<<m)+model[t+4096])&mask,m)])
        bound_updates=lower(high+[(k1,m)],[(k1,20)])
        pieces.append(dict(m=m,E=bound_E,updates=bound_updates))
    return dict(all_P=len(p),reached_P=len(active),collisions_original_all=collision(old,12,p),
      collisions_original_active=collision(old,12,active),collisions_new_all=collision(model,12,p),
      collisions_new_active=collision(model,12,active),common_thresholds=len(th),max_threshold=int(th.max()),
      min_threshold=int(th.min()),parity_necessary_groups=int((np.max(th.reshape(256,2),1)>np.min(hi.reshape(256,2),1)).sum()),
      threshold_sha256=hashlib.sha256(th.astype('<i4').tobytes()).hexdigest(),
      checked_increments=len(p),increment_errors=0,isolated_degree=cert,isolated_ranks=pieces,
      standalone_selector_minimum=sum(a['degree']-1 for a in cert),pricing=[price(35),price(36)])

def experiment(quick=False):
    model,dp=choose([12])
    assert not dp['missing'][12]
    db=cache()
    obs,err,bad=evaluate(db,3*model,6)
    sol=fit(obs,err,db['tol'])
    assert not bad and not sol['actual_failed'] and sol['min_slack']>0
    data=dict(fit=sol,phase_word_sha256=hashlib.sha256(obs.astype('<i8').tobytes()).hexdigest(),
              changed=dp['changed'],range_errors=bad,inputs=N)
    print('fit',dp['changed'],sol['min_slack'],sol['charge'],flush=True)
    old=W.copy()
    try:
        W[:]=model;out.classes.cache_clear()
        data['check']=domain(db,old,model)
        print('degrees',data['check']['isolated_degree'],flush=True)
        measured=out.replay(8192 if quick else N,Bridge,data)
        measured['map']='numerical low 12 bits and carry selector, emitted high increment and its inverse'
        measured['increment']=price(36)['total']
        measured['available']=measured['limit']-measured['increment']
        data['outer']=measured
        print('outer',measured['checked'],measured['margin'],measured['available'],flush=True)
        if not quick:
            np.save(HERE/'W12.npy',model.astype('<i2'));save('bridge12.json',data)
    finally:
        W[:]=old;out.classes.cache_clear()
if __name__=='__main__':experiment('--quick' in sys.argv)

