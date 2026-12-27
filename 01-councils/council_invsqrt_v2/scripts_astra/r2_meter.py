"""Read the actual Q36 emitters. Instrument their operation layers; match
the existing final text line by line. No file generation by the emitters."""
from r2_env import *
which=sys.argv[1]
src,outdir=(SRC,OUT) if which=='cut' else (LS,LO)
sys.path.insert(0,str(src))
import core as C, build as B, oracle, affine_erase as AE
NW=C.NW;K=C.K
events=[];lbl={};hold=[];runs=[];current=[]
def attach(mod,attr):
    f=getattr(mod,attr)
    def watch(c,src,tgt,*args,**kw):
        ident=len(events)
        d={'id':ident,'stage':c.tags[-1][1],'type':attr,'src':list(src),'tgt':list(tgt),'C':len(c.free)}
        events.append(d);current.append(d)
        i=len(c.ops)
        if attr=='game_add':d.update(cap=args[2],top_phase=kw.get('top_phase'),debt=list(args[1].values()))
        v=f(c,src,tgt,*args,**kw)
        current.pop()
        ops=c.ops[i:]
        if attr=='fwd':d['outcomes']=list(v.values())
        for op in ops:
            if id(op) not in lbl:lbl[id(op)]=ident;hold.append(op)
        d.update(products=c.toffolis_exp(ops),raw=c.toffolis(ops),HMR=sum(z[0] in ('HMR','ANDE','CANDE') for z in ops))
        return v
    setattr(mod,attr,watch)
orig=NW.run_moves
def logged(L,cap,moves,ops=None):
    if ops is None:return orig(L,cap,moves,ops)
    log=[]
    def intercept(name,f):
        def fn(*args):
            ret=f(*args)
            log.append((name,*args,*([ret] if name=='ghost' else [])))
            return ret
        return fn
    val=orig(L,cap,moves,{k:intercept(k,v) for k,v in ops.items()})
    current[-1].update(L=L,moves=moves,trace=log)
    return val
NW.run_moves=logged
for n in ('fwd','game_add','hybrid_add','cuccaro_add'):attach(NW,n)
attach(C.A,'add_gidney')
class Tag(str):
    def __new__(cls,s,tag):
        v=super().__new__(cls,s);v.label=tag;return v
def slots(op):
    return {'BBEG':0,'BEND':0,'CBEG':0,'CEND':0,'CREDIT':2,'CANDE':4,'ANDE':2}.get(op[0],1)
def breakdown(c):
    split=c.tags[-1][0]
    back=c.rev(c.ops[:split]);assert back==c.ops[-len(back):]
    fw=c.ops[:-len(back)]
    names=[];rev=[];pairs={}
    def rowkey(op,key):
        return lbl.get(id(op),key)
    for (i,key,_),(j,_,_) in zip(c.tags,c.tags[1:]+[(len(fw),'-',0)]):
        ops=fw[i:j];cur=None;stack=[];inverse=[]
        for op in ops:
            if op[0]=='BBEG':stack.append(op[1])
            bid=stack[0] if stack else -1
            base=(key,'f',bid,rowkey(op,-1))
            names.extend([base]*slots(op))
            if op[0]=='BEND':
                assert stack.pop()==op[1]
                if not stack:
                    inverse.append([(key,'r',bid,rowkey(s,-1)) for s in c.blocks[bid] for _ in range(slots(s))])
            if not stack and op[0]!='BEND' and key!='END':
                inverse.append([(key,'r',-1,rowkey(op,-1)) for _ in range(slots(K.Circ.mirror([op])[0]))])
        assert not stack
        if key!='END':
            rev.append([t for seg in inverse[::-1] for t in seg])
    names.extend(t for seg in rev[::-1] for t in seg)
    raw=K.kmx_text(c,list(range(22))).splitlines()
    assert len(names)+23==len(raw)
    lines=[Tag(s,k) for s,k in zip(raw,[('header','',-1,-1)]*23+names)]
    while True:
        t=B.simplify(lines)
        if len(t)==len(lines):break
        lines=t
    md=load(outdir/'build.json')
    assert md['quadratic']['products_saved']==md['quadratic']['signs_cancelled']==0
    hits={int(k):v for k,v in md['affine_rewrites'].items()}
    tr=AE.rewrite(lines,hits)
    pos=0;changes=[]
    for i,op in enumerate(lines):
        n=1
        if i in hits:
            typ,taps,test=hits[i]
            n=len(taps)+(len(taps)+2 if typ=='erase' else 0)+2*int(op.startswith('CSWAP'))
            changes.append((op.label,i,test,typ))
            for j in range(pos,pos+n):tr[j]=Tag(tr[j],op.label)
        pos+=n
    assert pos==len(tr)
    actual=(outdir/'invsqrt.kmx').read_text().splitlines()
    assert tr==actual
    return tr[23:],changes,md
def audit():
    c,md=B.make(oracle.config('root'))
    lines,changes,old=breakdown(c)
    assert c.peak==36
    stages=defaultdict(Counter);block=defaultdict(Counter);rows=defaultdict(Counter)
    owner={};credits={};created={};stack=[];conditional=[];cost=Counter();runs=[]
    for i,s in enumerate(lines):
        key,direction,bid,rid=s.label
        if not runs or runs[-1][2:]!=list(s.label):runs.append([i+24,i+24,*s.label])
        runs[-1][1]=i+24
        g,d,b=parse(s)
        entry=Counter(total_ops=1)
        if g=='PUSH_CONDITION':stack.append(b)
        if g=='POP_CONDITION':stack.pop()
        if g=='HMR':
            assert not stack and b is None and d[-1] not in owner
            owner[d[-1]]=s.label
            credits[d[-1]]=set()
            created[d[-1]]=i+24
            entry['HMR']=1
        if g=='BIT_STORE0':
            assert not stack and b!=d[0] and not credits[b]
            credits[d[0]].add(b); entry['credits']=1
        if g in ('CCX','CCZ','CSWAP'):
            controls=set(stack+([] if b==None else [b]))
            neg=set().union(*(credits[u] for u in controls))
            assert not controls&neg
            h=len(controls|neg);p=2.**-h
            entry.update({g:1,'products':p,'static':1,'guard'+str(h):1})
            if h:conditional.append((i+24,s.label,b,sorted(neg),created[b],p))
        cost.update(entry)
        stages[key+'/'+direction].update(entry)
        block[(key,direction,bid)].update(entry)
        if rid!=-1:rows[(rid,direction)].update(entry)
    assert not stack
    for st in load(outdir/'stages.json')['stages']:
        for k,side in [('forward','f'),('reverse','r')]:
            assert stages[st['stage']+'/'+side]['products']==st[k],(st,k,stages)
    # A conditional chain from an available anchor pays for all carries
    # strictly below the highest demanded ghost. Only overlaps within
    # a shared anchor have entitlement to a further leading-zero skip.
    bystage=defaultdict(Counter);hist=Counter()
    for rec in events:
        i=rec['id']
        rec['paid']={j:rows[i,j] for j in ('f','r') if rows[i,j]}
        if 'trace' not in rec:continue
        groups=defaultdict(lambda:defaultdict(set));anchors={0}
        for z in rec['trace']:
            if z[0]=='place':
                j,first,cond=z[1:]
                if cond is None:anchors.add(j)
                else:
                    a=max(u for u in anchors if u<j)
                    groups[a][j].add(cond)
            elif z[0]=='ghost' or (z[0]=='remove' and z[2] is None):anchors.remove(z[1])
        used=sum(1-2.**(-len(g)) for pos in groups.values() for g in pos.values())
        causes={m for pos in groups.values() for cl in pos.values() for m in cl}
        actual=sum(w[-1] for w in conditional if w[2] in causes)
        # One repeated placement can be mandatory in the original limited bank.
        guarded=Counter(z[3] for z in rec['trace'] if z[0]=='place' and z[3] is not None)
        assert sum(guarded.values())==sum(w[2] in causes for w in conditional)
        rec.update(union_min=used,paid_replays=actual,anchors={a:{j:sorted(gs) for j,gs in rows0.items()} for a,rows0 in groups.items()})
        hist[(rec['stage'],rec['L'],rec['cap'],actual,used)]+=1
        bystage[rec['stage']].update(calls=1,already_paid=actual,leading_skip=used)
    print(which,cost,dict(bystage),len(events),len(block))
    print(hist)
    taglist=[dict(stage=k[0],side=k[1],block=k[2],**v) for k,v in block.items()]
    report('meter_'+which,dict(stages=stages,cost=cost,matched=len(lines),rewrite=changes,events=events,blocks=taglist,rows=md['rows'],
            guards=conditional,credits=by_stage_credits(bystage),intervals_1based=runs,peak=c.peak),deps(src)+[outdir/'invsqrt.kmx',outdir/'build.json',outdir/'stages.json'])
def by_stage_credits(d):return dict(d)
if __name__=='__main__':audit()
