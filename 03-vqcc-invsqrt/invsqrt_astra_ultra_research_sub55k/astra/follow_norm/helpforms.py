from sparseproof import *
from variant_sweep import lift
from traces import model
from quadspan import dep,combo
import itertools
def character(k,i):
    return sum(1<<(11*j+i)for j in range(10)if j>=k and j+i<=10)
def auxval(d,t,p):
    return sum(a<<(11*k) for k,a in enumerate(next(r[2]for r in d['spec']if r[0]==t)[p][2]))
def hspace(d,p,erasable=7,omit=()):
    # Auxiliary strip erasable after P_{erasable+1} and the chosen high records.
    f=[1023,P[1],*fl(erasable+1).values()]
    net=model(d['nets'][p])
    vals=[auxval(d,t,p) for t in (2,6) if t<=erasable] + net[:11]
    base=[v&lift(w) for v in vals for w in f]
    ops=[(x if i not in omit else 0)for i,x in enumerate(net[11:])]
    deps=dep(base+ops)
    return [z>>len(base) for z in deps if combo(ops,z>>len(base))]
def helpcheck(d,p,first):
    a=auxval(d,first,p)
    net=model(d['nets'][p])
    f=[1023,P[1],*fl(first+1).values()]
    vals=net[:11]+[auxval(d,j,p)for j in (2,6,7)if j<first]
    base=[v&lift(w) for v in vals for w in f]
    components=hspace(d,p,7,(4,)if p==0 else ())
    print(p,first,len(components))
    for w in span(f):
        extra=[combo(net[11:],j)&lift(w)for j in components]
        _,solve=system(base+extra)
        z=solve(a)
        if z:
            code=0
            for i in z:
                if i>=len(base):code^=components[i-len(base)]
            print('possible',p,w,code,[i for i in range(17)if code>>i&1]);return
def main():
    d=json.load(open('pair4x.json'))
    helpcheck(d,0,8)
    helpcheck(d,1,7)
if __name__=='__main__':main()
