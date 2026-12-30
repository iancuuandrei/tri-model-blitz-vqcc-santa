from helpforms import *
def partial(v,p,late,net):
    i=(v & 2047).bit_length()-1
    assert v==character(0,i)
    out=0
    for k in range(10):
        st=[1<<j if j<11-k else 0 for j in range(11)]
        for step in late[p]:
            a,b,w=net[step]
            if w>>k&1:st[a],st[b]=st[b],st[a]
        out|=st[i]<<(11*k)
    return out
def residual(base):
    B={}
    def red(v):
        while v and (j:=v.bit_length()) in B:v^=B[j]
        return v
    for x in base:
        v=red(x)
        if v:B[v.bit_length()]=v
    piv=sorted(B.items(),reverse=True)
    def linear(v):
        for k,r in piv:
            if v>>(k-1)&1:v^=r
        return v
    return linear
def solvehelp(d,p,late):
    net=d['nets'][p]
    mod=model(net)
    src=mod[11:]
    cs=hspace(d,p,7,(4,)if p==0 else ())
    early=[(0 if i in late[p] else z)for i,z in enumerate(src)]
    one=span([1023,P[1],*fl(9).values()])
    two=span([1023,P[1],*fl(8).values()])
    base=[partial(v,p,late,net)for v in mod[:11]]
    if p==0:base += [auxval(d,7,0),auxval(d,6,0)^mod[8]^mod[15]]
    else:base+=[auxval(d,j,1)for j in (2,7,8)]
    raw=mod[:11]+[auxval(d,j,p)for j in ((2,6,7)if p==0 else(2,6))]
    A=residual([v&lift(w)for v in base for w in [1023,P[1],*fl(9).values()]])
    B=residual([v&lift(w)for v in raw for w in [1023,P[1],*fl(8).values()]])
    a=A(auxval(d,8,p)) if p==0 else 0
    b=B(auxval(d,7,p)) if p==1 else 0
    print('res',p,len(cs),a,b)
    tbl={}
    for s in one:
        aa=[A(combo(early,u)&lift(s)) for u in cs]
        if a and a not in span(aa):continue
        for t in two:
            bb=[B(combo(src,u)&lift(t)) for u in cs]
            z=system([(v<<120)|w for v,w in zip(aa,bb)])[1](a<<120|b)
            if z is None:continue
            val=0
            for i in z:val^=cs[i]
            tbl[s,t]=val
    return tbl
def main():
    d=json.load(open('pair4x.json'))
    for b in [(5,6,7),(5,6,7,8,9)]:
        late=((4,),b)
        a=solvehelp(d,0,late)
        c=solvehelp(d,1,late)
        z=sorted((a[k].bit_count()+c[k].bit_count(),k,a[k],c[k]) for k in a.keys()&c.keys())
        print('result',len(a),len(c),len(z),z[:5])
        if z:
            save('helper.json',dict(steps=late,options=z[:12]));return
if __name__=='__main__':main()


