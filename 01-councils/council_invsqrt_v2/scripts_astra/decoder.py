"""Materialize missing midpoint bits at the q cut, measure away again.
At backward reflection all erased D bits are reconstructed from reflected R."""
from reflection import root
from xag import *
def material(b,p,cut):
    # qh takes the top p variable digits. midpoint qhat=(2*qh+1)*2^(9-p).
    # square physical root in integer units U=2^(2p-18).
    unit=2*p-18
    assert unit>=0
    g=Graph(p+b)
    y=[1]+g.ins[:p]+[1]
    # base error centered for all integer values r in [1,1024].
    # qhat^2 - low*1024 + 2^(9+b) - 512 - 1/2
    bias=(1<<(9+b+unit))-(512<<unit)-((1<<unit)//2)
    W=22+unit
    # Fuse subtraction into product heap so carries are paid once.
    cols=[[] for i in range(W)]
    for i,xi in enumerate(y):
        for j in range(i,len(y)):
            h=i+j+(i!=j)
            if cut<=h<W:cols[h].append(g.prod(xi,y[j]))
    for j,u in enumerate(g.ins[p:]):
        h=10+unit+j; cols[h].append(u^1);bias-=1<<h
    for i in range(W):
        if bias>>i&1:cols[i].append(1)
    return g,g.pile(cols)[10+b+unit:]
def entries(p,cut):
    # sum of omitted square columns bounded by replacing every bit with 1
    return sum(1<<(i+j+(i!=j)) for i in range(p+2) for j in range(i,p+2) if i+j+(i!=j)<cut)
def inverse(b):
    # At backward reflection, R=(1024D-n)*64+2*stair-1-1536^2*64.
    # A=(n>>10)=(R+1536^2*64-16)>>16, including t=1024, stair<=7
    g=Graph(28)
    return g,g.add(g.ins,const((1536**2<<6)-16,28))[16+b:]
def main():
    report={}
    plans={}
    for b in range(1,8):
        p=13-b
        p=max(p,9)
        while True:
            # abs root err <= 2^(9-p)+2^-15 relative to q plus measured sq error <1
            base=(1<<(21-p))+2
            if base<512*((1<<b)-1):break
            p+=1
        cut=0
        while base+entries(p,cut+1)/(1<<(2*p-18))<512*((1<<b)-1)-1:cut+=1
        g,f=material(b,p,cut)
        v,r=inverse(b)
        exp=g.budget(f,10+28+12-p-b)
        rev=v.budget(r,10+12)
        plan=dict(retained=b,p=p,cut=cut,err_upper=base+entries(p,cut)/(1<<(2*p-18)),space=512*((1<<b)-1),square=exp,restore=rev)
        plan['Q']=max(67,exp['Q'],rev['Q'])
        plan['products']=1149.5+exp['CCX']+rev['CCX']
        plan['HMR']=954+2*(12-b)+exp['HMR']+rev['HMR']
        plan['score']=plan['Q']*(plan['products']+price(17348404,33,1))
        report[b]=plan
        plans[b]=(g,f,v,r)
    for x in chunks(65536):
        n,k=norm(x)
        d,z,q,r=root(n)
        for b,(g,f,v,r) in plans.items():
            p=report[b]['p']
            ax=(n>>10)&((1<<b)-1)
            want=n>>(10+b)
            replay(g,[(q>>(25-p),p),(ax,b)],f,want)
            replay(v,[(z-(1536**2<<6),28)],r,want)
    print([(b,m['p'],m['cut'],m['square']['CCX'],m['restore']['CCX'],m['Q'],m['score']) for b,m in report.items()])
    dump('decoder',dict(n=N,rows=report,sign_mismatches=0),[HERE/'xag.py',HERE/'reflection.py',LOW/'lowtof.json'])
if __name__=='__main__':main()
