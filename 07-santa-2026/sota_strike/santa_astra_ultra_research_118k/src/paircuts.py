from universe import *
from collections import defaultdict
import time
def force(u,no=None):
    """Fixed point with one forbidden value, plus a bitset of second omissions.
    Suppress every rule currently depending on its own result, then trim vertices
    with no possible productive path to a demanded output. Repeat to stability."""
    n=u.n;s=u.s
    full=(1<<n)-1
    vs=set(u.useful)
    if no is not None:vs.discard(no)
    ed={z:u.ops[z] for z in vs}
    roots=set(u.roots)
    loops=0
    while True:
        loops+=1
        reach=[full]*s+[0]*(n-s)
        while True:
            changed=False
            for z in vs:
                t=reach[z];val=t
                for a,b,o in ed[z]:val|=reach[a]&reach[b]
                val &= ~(1<<z)
                if val!=t:reach[z]=val;changed=True
            if not changed:break
        cant=0
        for z in roots:
            if reach[z]==0:return None
            cant|=full^reach[z]
        # Eliminating a rule in which one premise cannot be made before
        # its own result is sound. Test productivity in the remainder.
        todo=list(roots);alive=set(roots)
        delta=False
        while todo:
            z=todo.pop()
            if z not in vs:return None
            bit=1<<z
            keep=[(a,b,o) for a,b,o in ed[z] if (reach[a]&reach[b]&bit)]
            if len(keep)!=len(ed[z]):delta=True;ed[z]=keep
            for a,b,o in keep:
                for v in (a,b):
                    if v>=s and v not in alive:todo.append(v);alive.add(v)
        if not delta and len(alive)==len(vs):break
        vs=alive
        assert loops<=n
    necessary={v for v in vs if (cant>>v)&1}
    return necessary,vs,ed,loops

def implications(u,vals,allvars=False):
    a0={u.ix[v] for v in vals if u.ix[v] in u.options}
    ret={}; gates=[];pairs=defaultdict(set);n=0;t=time.process_time()
    for v in sorted(u.options if allvars else a0):
        m=force(u,v)
        if m is None:ret[v]=None;continue
        allowed,pruned,es,it=m
        must=allowed&u.options
        no=(u.options-pruned)-{v}
        ret[v]=(must,no,es)
        for w in must:pairs[v].add(w);pairs[w].add(v)
        n+=len(no)
    return ret,pairs,n,time.process_time()-t

def match(A,pairs):
    pair={}
    def augment(v,seen):
        for w in pairs.get(v,[]):
            if w in seen:continue
            seen.add(w)
            if w not in pair or augment(pair[w],seen):
                pair[w]=v;return True
        return False
    for v in sorted(A):augment(v,set())
    return pair

def one(i,mode='AB2'):
    p=load()[i];a=Graph(p,programs()[i]);b=Graph(p,programs(SCRATCH)[i])
    val=variants(i,a,b)[mode]
    u=Universe(p,val)
    ret,pairs,n,elapsed=implications(u,a.v)
    A={u.ix[v] for v in a.v if u.ix[v] in u.options}
    pair=match(A,pairs)
    print(i,mode,'L',len(a.prog),'forced',len(u.mandatory)+len(u.roots),'A optional',len(A),'paircuts',sum(len(pairs[v]) for v in A),'matching',len(pair),'implications',n,'cpu_s',elapsed)
    print('strong',sorted([(len(j[0]),len(j[1]),u.v[v]) for v,j in ret.items() if j],reverse=True)[:10])
    print('new mandatory',sum(j is None for j in ret.values()))
if __name__=='__main__':one(sys.argv[1] if len(sys.argv)>1 else IDS[0],sys.argv[2] if len(sys.argv)>2 else 'AB2')
