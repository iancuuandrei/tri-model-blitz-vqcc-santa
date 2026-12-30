from variants import *
def lift(v):return sum(2047<<(11*k) for k in range(10)if (v>>k)&1)
def check_linear(val,vs,i):
    F=[1023,P[1],*fl(i).values()]
    affected=0
    for v in F:affected|=v
    basis=[v&lift(f) for v in vs for f in F]
    _,test=system(basis)
    return test(val) is not None
def checklane(base,vals):
    # For erasing a_t the remaining flags can distinguish k<t except one relation.
    # This relation is sum_{k=2..u} row[k] = 0, u being the last odd threshold <=t.
    out=0
    for t in (8,7,6):
        u=(t-1)|1
        m=(1<<(11-u))-1
        r=0
        for k in range(2,u+1):r ^= (vals[t]>>(11*k))&m
        basis=[]
        for j in (2,6,7):
            if j>=t:continue
            for f in [1023,P[1],*fl(t+1).values()]:
                z=0
                for k in range(2,u+1):
                    if (f>>k)&1:z^=vals[j]>>(11*k)
                basis.append(z&m)
        if system(basis)[1](r) is None:out|=1<<(t-6)
    return out
def menu(d,t):
    opts={}
    for u,a,q,b,r in case(d,t):
        for l in span(q):
            for h in span(r):
                x,y=l^a,h^b
                z=tuple(normed(combo(model(n),mask))for n,mask in zip(d['nets'],[x,y]))
                cost=sum(2*(m>>11).bit_count()+(m&2047).bit_count()for m in (x,y))
                if z not in opts or cost<opts[z][0]:opts[z]=(cost,x,y)
    return opts
def run():
    d=json.load(open('pair4x.json'))
    opts={t:menu(d,t)for t in (2,6,7,8)}
    print({t:len(v)for t,v in opts.items()},flush=True)
    save('choices.json',{'opts':{t:list(v.values())for t,v in opts.items()}})
    for p in (0,1):
        bases=model(d['nets'][p])
        space=[set(z[p] for z in opts[t])for t in opts]
        print('side',p,list(map(len,space)))
        best=4;hist=collections.Counter();wit=None
        for z in product(*space):
            vals=dict(zip(opts,z))
            m=checklane(bases,vals);hist[m]+=1
            if m.bit_count()<best:
                best=m.bit_count();wit=z
        print(hist,best,wit,flush=True)
if __name__=='__main__':run()
