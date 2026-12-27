"""Incremental arithmetic DAGS relaxation and exact rounded certificates."""
from proof_lp import *
from paircuts import force
import sys
sys.path.insert(0,str(ROOT/'vendor'))
class Tight(Relax):
    def __init__(self,u):
        super().__init__(u);self.nsent=0
    def conditional(self,vals):
        # If d is omitted the possible recipes of z shrink. Among those no longer
        # possible at most one is chosen, and it can be chosen only if d is paid.
        for d in vals:
            res=force(self.u,d)
            if res is None:self.row([d],[],1);continue
            must,usable,proper,_=res
            for z in sorted(self.u.options & must):self.row([d,z],[],1)
            for z in sorted(self.u.options-usable-{d}):self.row([d],[z],0)
            for z in sorted(usable):
                if len(proper[z])==len(self.byhead[z]):continue
                bad=[j for j in self.byhead[z] if self.rules[j-self.u.n][1:] not in proper[z]]
                # Skip implications already encoded by direct input use.
                if bad and any(d not in self.rules[j-self.u.n][1:3] for j in bad):
                    self.row([d],bad,0)
    def initialize(self):
        import highspy as hi,numpy as np
        self.nsent=0
        self.s=h=hi.Highs()
        h.setOptionValue('output_flag',False)
        h.setOptionValue('threads',1)
        h.setOptionValue('parallel','off')
        h.setOptionValue('presolve','off')
        h.setOptionValue('solver','simplex')
        h.setOptionValue('simplex_strategy',1)
        h.setOptionValue('time_limit',90.0)
        h.addVars(self.n,np.zeros(self.n),np.ones(self.n))
        h.changeColsCost(self.n,np.arange(self.n,dtype=np.int32),np.array(self.cost,float))
    def solve_bound(self):
        import highspy as hi,numpy as np
        if not hasattr(self,'s'):self.initialize()
        h=self.s
        l=self.cl[self.nsent:]
        if l:
            start=np.array([0]+[len(q) for q,r in l],dtype='int32').cumsum(dtype='int32')
            col=np.fromiter((i for q,r in l for i in q),'int32')
            rhs=np.array([r for q,r in l],float)
            st=h.addRows(len(l),rhs,np.full(len(l),hi.kHighsInf),len(col),start,np.abs(col)-1,np.sign(col).astype(float))
            if st!=hi.HighsStatus.kOk:raise RuntimeError('invalid rows')
            self.nsent=len(self.cl)
        h.run()
        if h.getModelStatus()!=hi.HighsModelStatus.kOptimal:raise RuntimeError(h.modelStatusToString(h.getModelStatus()))
        sol=h.getSolution()
        coef=[(i,max(0,int(round(v*SCALE)))) for i,v in enumerate(sol.row_dual) if v*SCALE>=0.5]
        lb=self.evaluate(coef)
        assert lb/SCALE<=h.getObjectiveValue()+1e-4
        return lb,coef,sol.col_value
def write_cert(name,i,m,cond,cuts,best):
    v,q=best
    active={j for j,c in q}
    indices=sorted({j for j in active if j>=len(m.cl)-len(cuts)})
    base=len(m.cl)-len(cuts)
    reindex={j:base+k for k,j in enumerate(indices)}
    obj=dict(id=i,mode=name,universe=m.u.v,variables=m.n,base=base,cond=cond,cuts=[cuts[j-base] for j in indices],
        scale=SCALE,weights=[(j if j<base else reindex[j],wt) for j,wt in q],dual_numerator=v,
        rule_hash=hashlib.sha256(repr(m.rules).encode()).hexdigest())
    save(f'evidence/{i}_{name}_integer.json',obj)

def check_cert(path,p):
    d=json.loads(path.read_text());u=Universe(p,set(d['universe']));m=Tight(u)
    assert u.v==d['universe'] and m.n==d['variables'] and d['scale']==SCALE
    assert hashlib.sha256(repr(m.rules).encode()).hexdigest()==d['rule_hash']
    assert set(d['cond'])<=u.options
    m.conditional(d['cond'])
    assert len(m.cl)==d['base']
    for C,q in d['cuts']:m.cut(C,q)
    val=m.evaluate(d['weights'])
    assert val==d['dual_numerator']
    return (val+SCALE-1)//SCALE
def perform(i,arm,rounds,condmode,P,A,B,quiet=False):
    a=Graph(P[i],A[i]);b=Graph(P[i],B[i])
    upper=len(set(a.v))-a.s
    values=variants(i,a,b)[arm]
    u=Universe(P[i],values)
    m=Tight(u)
    name=arm+str(condmode)
    start=time.process_time()
    cond=sorted({u.ix[v] for v in set(a.v)} & u.options) if condmode==1 else (sorted(u.options) if condmode>1 else [])
    if cond:m.conditional(cond)
    preprocessing=time.process_time()-start
    cuts=[];values=[];best=(0,[])
    for step in range(rounds):
        v,q,x=m.solve_bound();values.append(v/SCALE)
        if v>best[0]:best=v,q
        if not quiet:print(i,name,step,len(m.cl),round(v/SCALE,5),'cpu',round(time.process_time()-start,3),flush=True)
        if step+1==rounds or v>(upper-1)*SCALE:break
        extra=m.separate(x)
        if not extra:break
        cuts+=extra
    write_cert(name,i,m,cond,cuts,best)
    v,q=best
    lb=(v+SCALE-1)//SCALE
    assert lb<=upper
    return dict(id=i,mode=name,universe=u.n,raw_rules=u.raw_edges,eligible_rules=len(m.rules),constraints=len(m.cl),
      n_cuts=len(cuts),active_multipliers=len(q),objective_sequence=values,exact_numerator=v,scale=SCALE,lower_bound=lb,upper=upper,
      reference=len(A[i]),preprocessing=preprocessing,cpu_s=time.process_time()-start)
if __name__=='__main__':
    mode=sys.argv[1];r=int(sys.argv[2]);cd=int(sys.argv[3]);pick=sys.argv[4] if len(sys.argv)>4 else 'all'
    P=load();A=programs();B=programs(SCRATCH);out=[]
    for i in (IDS if pick=='all' else [pick]):
        z=perform(i,mode,r,cd,P,A,B)
        print(z,flush=True)
        out.append(z);save('results/tight_'+mode+str(cd)+'_'+pick+'.json',out)

