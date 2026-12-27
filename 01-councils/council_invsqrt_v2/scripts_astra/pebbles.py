"""Finite register-cut pebbling MILP and exact stochastic carry subgame.
No solver imports before forcing a single CPU thread. No circuits written."""
from common import *
from fractions import Fraction
from collections import Counter,defaultdict,deque
from functools import lru_cache
import highspy as hi
def recorded_low():
    here=os.getcwd();sys.path.insert(0,str(LOW))
    os.chdir(LOW)
    try:
        import lowtof
        class Meter(lowtof.Compact):
            def __init__(self,w):
                self.peaks=Counter()
                super().__init__(w)
            def take(self,n):
                z=super().take(n)
                label=getattr(self,'mark','input')
                self.peaks[label]=max(self.peaks[label],self.Q-len(self.free))
                return z
        lowtof.Compact=Meter
        c=lowtof.costbuild(67)
        assert c.stats()['toffoli']==1149.5
        a=defaultdict(Counter)
        weight=1
        for label,side,(op,q,m) in c.seq():
            e=a[label]
            e[op]+=1
            if op=='PUSH_CONDITION':weight*=.5
            if op=='POP_CONDITION':weight*=2
            if op in ('CCX','CCZ','CSWAP'):e[side]+=weight
        for s in a:a[s]['peak']=c.peaks[s]
        a['reflect']['peak']=max(a['reflect']['peak'],50)
        a['shift']['peak']=max(c.peaks['emit'],a['shift']['peak'])
        a['handover']['peak']=50
        assert a['shift']['peak']==67
        assert sum(v['HMR'] for v in a.values())==954
        return dict(a)
    finally:
        os.chdir(here);sys.path.remove(str(LOW))
def flow(edges,Q):
    # Edges are pre-expanded valid transitions including live wires and pending
    # debt. A blocked edge has upper bound zero. Unit flow with binary arcs.
    solver=hi.Highs()
    solver.setOptionValue('output_flag',False)
    solver.setOptionValue('threads',1)
    solver.setOptionValue('mip_rel_gap',0.)
    solver.setOptionValue('mip_abs_gap',0.)
    vs=sorted(set(e[i] for e in edges for i in [0,1]))
    var=[]
    for src,dst,q,c,txt in edges:
        assert int(c*8)==c*8
        var.append(solver.addVariable(lb=0,ub=int(q<=Q),obj=int(c*8),type=hi.HighsVarType.kInteger))
    for k in vs:
        s=sum((int(u==k)-int(v==k))*var[j] for j,(u,v,*_) in enumerate(edges))
        solver.addConstr(s==int(k=='start')-int(k=='done'))
    solver.run()
    # independent dynamic program certifies infeasibility or integer optimum
    @lru_cache(None)
    def dp(v):
        if v=='done':return 0
        return min([int(c*8)+dp(w) for u,w,q,c,_ in edges if u==v and q<=Q]+[10**15])
    if dp('start')>=10**15:
        assert solver.getModelStatus()==hi.HighsModelStatus.kInfeasible
        return None
    assert solver.getModelStatus()==hi.HighsModelStatus.kOptimal
    val=solver.getObjectiveValue()
    assert abs(val-dp('start'))<1e-6
    chosen=[edges[i][-1] for i,v in enumerate(solver.getSolution().col_value) if v>.5]
    return dict(products=val/8,path=chosen)
def segment(rows):
    return [('start' if i==0 else str(i),'done' if i+1==len(rows) else str(i+1),q,c,n) for i,(n,q,c) in enumerate(rows)]
def graphs(low):
    x=load(OUT/'stages.json')['stages']
    simple=[(a['stage'],a['peak'],a['expected']) for a in x]
    g={'Cut9':segment(simple)}
    # Every stage combines both directions: the live output is passed to the
    # next nested stage. Ghost bills straddling a stage are included in it.
    r=segment([('thermometer',33,90.5),('reflect',50,35),('root',low['root']['peak'],406),('DIV',low['divide']['peak'],532),('shift',low['shift']['peak'],86)])
    for si,v in load(HERE/'decoder.json')['rows'].items():
        b=int(si);d='root_no_high_'+si
        r+=[('2',d,low['root']['peak']-(12-b),406,'ghost Dhigh around root '+si),
            (d,'3',max(v['square']['Q'],v['restore']['Q']),v['products']-1149.5,'rematerialize and pay '+si)]
    g['lowtof']=r
    # A relaxation with all row scratch free, thermometer->k4 provided free,
    # even a zero-cost reconstruction of D after root. DIV keeps its actual operands.
    g['low_relax']=segment([('thermometer',32,90.5),('reflect',32,35),('root',32,406),('DIV',44,532),('shift',30,86)])
    # Prior Council 1 reported gates (not a fresh executable). DD6 includes
    # 116 + 249; 168-20 net scale+END. CR6 132 and 168-18 are projections.
    g['DD6']=segment([('NORM',35,94.25),('ROOT',35,54),('CENTRE',35,30.5),('DIV1',35,251.5),('DIV2',35,263.5),
                      ('LOW',35,116),('LIFT+RECOVERY',35,249),('MAIN',35,371.5),('END_net',35,148)])
    g['CR6_scenario']=segment([('front',35,771.75),('LOW',35,132),('LIFT+RECOVERY',35,191.5),('MAIN',35,367.5),('END_net',35,150)])
    # Whole-register ghosts may not cross a read. Below are independent
    # optimistic cuts, granting other operations even their ancillas for free.
    for name,q,m in [('CR7',36,7),('DD6',35,6),('CR6',35,6)]:
        g[name+'_main_interface']=segment([('k3+v+field24',27+m,0),('two clean forward',29+m,0)])
    return g
def game(L,C):
    # Exact carry-chain MDP. S=(live, known odd ghosts, top already reached).
    # If predecessor is present, a debt is payable by a free CZ even when
    # the carry it generated was not retained. The unlimited classical
    # side chooses a continuation after each independent HMR.
    allbits=(1<<L)-1
    def state(p,g,t):
        ready=(1|(p<<1))&allbits
        return (p,g&~(ready|p),t or bool(p&(1<<(L-1))))
    root=state(0,0,False);end=state(0,0,True)
    adj={};todo=[root]
    while todo:
        s=todo.pop()
        if s in adj:continue
        p,g,t=s
        edges=[];adj[s]=edges
        if s==end:continue
        pred=1|p<<1
        for j in range(L):
            u=1<<j
            if u&p:
                a=state(p^u,g,t)
                b=state(p^u,g|u,t)
                edges.append((0,a,b))
            elif u&pred and p.bit_count()<C:
                a=state(p|u,g,t);edges.append((1,a,a))
        for _,a,b in edges:
            if a not in adj:todo.append(a)
            if b not in adj:todo.append(b)
    # Exact dyadic Bellman certificate. All zero-cost edges lower live count.
    val={end:Fraction(0)};policy={};iterations=0
    while True:
        changed=False;iterations+=1
        for s,choices in adj.items():
            if s==end:continue
            for c,a,b in choices:
                if a in val and b in val:
                    cand=c+(val[a]+val[b])/2
                    if s not in val or val[s]>cand:val[s]=cand;changed=True;policy[s]=(c,a,b)
        if not changed:break
        assert iterations<256
    assert root in val
    # Any finite complete strategy induces a subsolution. Equality achieved
    # on the explicit actions below; properness follows from finite cost
    # and at most C consecutive free removals.
    for s,w in val.items():
        if s==end:continue
        assert w==min(c+(val[a]+val[b])/2 for c,a,b in adj[s] if a in val and b in val)
    seen=set();todo=[root]
    while todo:
        s=todo.pop()
        if s in seen or s==end:continue
        seen.add(s);c,a,b=policy[s];todo.extend([a,b])
    optimum=val[root]+1 # top output product once
    return dict(states=len(adj),strategy_nodes=len(seen),sweeps=iterations,exact=str(optimum),cost=float(optimum),
                policy=[[s,policy[s]] for s in sorted(seen)])
if __name__=='__main__':
    m=recorded_low()
    print(m,flush=True)
    games={}
    for L in (6,7):
        for C in range(2,L+1):
            v=game(L,C);games[f'{L}/{C}']=v
            print(L,C,v['exact'],v['states'],flush=True)
    gg=graphs(m)
    sol={k:{q:flow(g,q) for q in list(range(30,37))+([43,44,66,67] if k.startswith('low') else [])} for k,g in gg.items()}
    for k,v in sol.items():print(k,{q:s and s['products'] for q,s in v.items()})
    dump('pebbles',dict(meter=m,typed_arcs=gg,milp=sol,stochastic=games),[OUT/'stages.json',LOW/'lowtof.py',HERE/'decoder.json',HERE.parent.parent/'council_invsqrt/ROUND3_NEON.md'])
