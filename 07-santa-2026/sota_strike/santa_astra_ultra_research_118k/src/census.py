from core import *
from count import heuristic
import statistics,random
def anatomy(g):
    p=g.p;s=g.s;n=g.n;t=g.roots
    def tier(u):
        a=g.v[u]
        return 0 if a**3<p.limit else (1 if a**3<p.limit**2 else 2)
    bins=[tier(u) for u in range(n)]
    nonroot=[u for u in range(s,n) if u not in t]
    priv=set();read=Counter();slots=[];repeated=0;directstart=0;vread=Counter()
    for r in sorted(t):
        todo=[r];q=[]
        while todo:
            u=todo.pop()
            assert u not in priv
            priv.add(u)
            for x in g.parents[u]:
                if x>=s and x not in t and len(g.uses[x])==1:
                    todo.append(x)
                elif x>=s:q.append(x)
                else:directstart+=1
        read.update(set(q));vread.update(set(g.v[u] for u in q))
        repeated+=len(q)-len(set(q));slots+=q
    m=len(t);L=n-s
    R=len(read);C=sum(read.values());rr=len(t&read.keys());aux=L-len(priv)-(R-rr)
    assert len(slots)+directstart==len(priv)+m
    assert L==2*R+(C-R)+aux-rr+repeated+directstart-m
    f1=sum(len(g.uses[u])==1 for u in nonroot)
    fan2=sum(len(g.uses[u])>=2 for u in nonroot)
    assert m+f1+fan2==L
    highmask=sum(1<<j for j,tgt in enumerate(p.targets) if 10*tgt>=p.targets[-1])
    hc=Counter()
    for u in range(s,n):
        h=g.cover[u]&highmask
        lo=g.cover[u]&~highmask
        hc['both' if h and lo else 'hi' if h else 'lo' if lo else 'dead']+=1
    assert hc['dead']==0
    live={u for u in range(s) if g.uses[u]}
    wall=[0,0,0];nw=0
    for u in range(s,n):
        for a in g.parents[u]:
            if g.last[a]==u:live.discard(a)
        if g.uses[u]:live.add(u)
        if len(live)>=44:
            for a in live:wall[bins[a]]+=1
            nw+=1
    peak=max(g.width+[0])
    nt=sum(g.cover[u].bit_count()==1 for u in range(s,n))
    # Order-independent, but tied to the exact SSA derivation
    core=sum(g.cover[u].bit_count()>=10 for u in range(s,n))
    high2=sum(bins[u]==2 and len(set(g.uses[u]))>=2 for u in nonroot)
    abovehalf2=sum(g.v[u]**2>=p.limit and len(set(g.uses[u]))>=2 for u in nonroot)
    abovehalf=sum(g.v[u]**2>=p.limit for u in range(s,n))
    mult=sum(g.op[u]=='*' for u in range(s,n))
    products=sum(g.op[u]=='*' and bins[u]==2 for u in nonroot)
    # Exact uncharged identities. Output fan includes both reads of a square.
    return dict(L=L,m=m,private=len(priv),private_extra=len(priv)-m,one_shared=f1-(len(priv)-m),fan1=f1,fan2=fan2,
        shared=L-len(priv),R=R,readers=C,borrow=C-R,vR=len(vread),vreaders=sum(vread.values()),root_R=rr,
        extra_slots=directstart+repeated,aux=aux,one_target=nt,many_targets=L-nt,core10=core,
        high2=high2,upperhalf2=abovehalf2,upperhalf=abovehalf,mul=mult,highprod=products,nt_high=sum(bins[u]==2 for u in nonroot),
        hi=hc['hi'],lo=hc['lo'],both=hc['both'],hi_targets=highmask.bit_count(),peak_live=peak,peak_write=g.peak,live48=int(peak==48),write48=int(g.peak==48),
        w44=nw,w44lo=wall[0],w44mid=wall[1],w44hi=wall[2])
def avg(x):return sum(x)/len(x)
def correlation(x,y):
    if len(x)<2 or min(x)==max(x) or min(y)==max(y):return None
    return statistics.correlation(x,y)
def analyze():
    P=load();A=programs();B=programs(SCRATCH);pr=rows(PRIORITY)
    tab=[]
    for i,p in P.items():
        a=Graph(p,A[i]);b=Graph(p,B[i])
        r=dict(id=i,family=p.family,bin=p.bin,priority=int(i in pr),cohort=int(i in IDS),bits=p.bits,
            inputs=len(p.starts),targets=len(p.targets),LB48=heuristic(p)[0] if i in pr else 0,
            A_only=len(set(a.v)-set(b.v)),B_only=len(set(b.v)-set(a.v)),both_aux=len((set(a.v)&set(b.v))-set(p.starts)-set(p.targets)))
        for k,g in [('A',a),('B',b)]:
            z=anatomy(g)
            for m,u in z.items():r[k+'_'+m]=u
        if i in pr:assert r['LB48']==int(pr[i]['LB48']) and r['A_peak_live']==int(pr[i]['peak']),(i,r['A_peak_live'],pr[i])
        tab.append(r)
    table('results/anatomy.csv',tab)
    keys=[k for k in tab[0] if k not in ['id','family','bin','priority','cohort']]
    groups={'all':tab,'priority':[r for r in tab if r['priority']],
       'priority215':[r for r in tab if r['priority'] and r['A_L']>120],
       'cohort':[r for r in tab if r['cohort']],
       'core9':[r for r in tab if r['cohort'] and r['priority']]}
    for f in sorted(set(p.family for p in P.values())):groups[f]=[r for r in tab if r['family']==f]
    for b in (20,30,40,50,60):
        groups[str(b)]=[r for r in tab if r['priority'] and r['bin']==b]
        groups['lab'+str(b)]=[r for r in tab if r['family']=='independent' and r['bin']==b]
    groups['40large']=[r for r in groups['40'] if r['targets']>=28]
    groups['40small']=[r for r in groups['40'] if r['targets']<=16]
    for k in ('40large','50','60'):
        for wall in (0,1):
            groups[k+'wall'+str(wall)]=[r for r in groups[k] if r['A_write48']==wall]
    out={}
    for name,G in groups.items():
        if not G:continue
        z={k:sum(r[k] for r in G) for k in keys}
        z['rows']=len(G)
        for t in ('A','B'):
            z[t+'_read_rate']=z[t+'_readers']/max(1,z[t+'_R'])
            z[t+'_read_rate_value']=z[t+'_vreaders']/max(1,z[t+'_vR'])
        if all(r['priority'] for r in G):
            for t in ('A','B'):
                for v in ('L','m','fan1','fan2','private','private_extra','one_shared','shared','core10','R','borrow','aux','one_target','many_targets'):
                    z[t+'_rho_'+v]=z[t+'_'+v]/z['LB48']
            z['pooled145']=29*z['LB48']//20
            z['rowwise145']=sum(29*r['LB48']//20 for r in G)
            z['ref_worse']=sum(r['A_L']*20>29*r['LB48'] for r in G)
            for v in ('fan1','fan2','private','core10','high2','upperhalf2','mul','w44','R','borrow'):
                z['corr_rho_'+v]=correlation([r['A_L']/r['LB48'] for r in G],[r['A_'+v]/r['A_L'] for r in G])
            z['corr_rho_reads']=correlation([r['A_L']/r['LB48'] for r in G],[r['A_readers']/max(1,r['A_R']) for r in G])
        z['B_higher_readers_and_longer']=sum((r['B_readers']*r['A_R']>r['A_readers']*r['B_R']) and r['A_L']<r['B_L'] for r in G)
        z['A_less']=sum(r['A_L']<r['B_L'] for r in G)
        z['B_less']=sum(r['A_L']>r['B_L'] for r in G)
        out[name]=z
    print('grp n L m LB rho root private_extra one_shared fan2 readers/R wall_live/write A_only B_only')
    for k in ('20','30','40','40large','50','60','priority','independent','priority215','core9'):
        z=out[k]
        print(k,z['rows'],z['A_L'],z['A_m'],z['LB48'],*(round(z['A_rho_'+v],4) for v in ('L','m','private_extra','one_shared','fan2')),round(z['A_read_rate'],4),z['A_live48'],z['A_write48'],z['A_only'],z['B_only'])
    for k in ('mixed','all','priority215','independent','core9'):
        z=out[k]
        print(k,{j:z[j] for j in ('A_L','B_L','A_m','A_hi','A_lo','A_both','A_hi_targets','A_less','B_less','B_higher_readers_and_longer','A_read_rate','B_read_rate','A_live48','A_write48')})
    save('results/census.json',out)
if __name__=='__main__':analyze()
