from quadspan import *
import collections
def words(L):
    import itertools
    for line in open(f'n{L}.txt',encoding='utf8'):
        first,*groups=line.split('|')
        head=[(z>>4,z&15) for z in map(int,first.split()[1:])]
        opts=[list(map(int,g.split())) for g in groups]
        yield head,opts
def unfold(edges,mask):
    return [(u,v,sum(((z>>j)&1)<<i for i,z in enumerate(mask))) for j,(u,v) in enumerate(edges)]
def normmask(pairs,L=6):
    st=[list(range(L-k))+[-1]*k for k in range(L)]
    out=[]
    for a,b,v in pairs:
        m=0
        for k,r in enumerate(st):
            if (v>>k)&1:
                if r[a]!=-1 or r[b]!=-1:m|=1<<k
                r[a],r[b]=r[b],r[a]
        out.append((a,b,m))
    return tuple(out)
def lead_mask(net,L=11,K=9):
    base=model(net)
    leading=sum(1<<(11*i+10-i) for i in range(10))
    return [sum(int((v>>(i*11+10-i))&1)<<i for i in range(10)) for u in dep([x&~leading for x in base]) if (v:=combo(base,u))]
def canonical(b):
    h={}
    for v in b:
        while v:
            a=v.bit_length()
            if a in h:v^=h[a]
            else:h[a]=v;break
    for j in sorted(h):
        for i in range(j+1,11):
            if i in h and h[i]>>(j-1)&1:h[i]^=h[j]
    return tuple(sorted(h.values()))
def priority(net):
    # A Pj flag can be retired by the XOR of all first j leading magnitudes.
    basis=lead_mask(net)
    h=canonical(basis)
    s=span(h)
    hits=[j for j in range(2,10) if (1<<j)-1 in s]
    return h,hits
def all6():
    for head,opts in words(6):
        for a,b,c,d in product(*opts[:4]):
            if (a^d) not in opts[4]: continue
            yield unfold(head,[0,a,a,b,b,c,c,d,d,a^d])
def mixed(n6,n5=None):
    if n5 is None:n5=[e for e in nm() if (e[0]&1) and (e[1]&1)]
    return nm()[:5]+[(2*a,2*b,v)for a,b,v in n6]+n5
def main():
    seen=set();hists=collections.Counter()
    chosen={}
    for net in all6():
        f=mixed(net)
        m=tuple(model(f))
        if m in seen:continue
        seen.add(m)
        care(f)
        h,hits=priority(f)
        if h not in hists:chosen[h]=f
        hists[h]+=1
    print(len(seen),len(hists))
    for h,c in hists.most_common():
        n=chosen[h]
        h,hits=priority(n)
        print(h,hits,c,'avail',[j for j in range(2,10) if quad(n,j)[1] is not None],flush=True)
        if len(hits)>=2:print(n,flush=True)
    save('factors.json',dict(n=len(seen),cases=[dict(basis=h,count=c,net=chosen[h],hits=priority(chosen[h])[1])for h,c in hists.items()]))
if __name__=='__main__':main()
