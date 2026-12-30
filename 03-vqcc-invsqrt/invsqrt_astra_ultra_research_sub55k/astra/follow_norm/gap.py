from compressed import *
from traces import model
from quadspan import *
from make_pairs import readbanks,unpack
from controlspace import *
def lift(net,h,t):
    v=model(net)
    u=span([P[i] ^ (P[3] if i%2 else 0)for i in range(2,t+1)]+[P[1]])
    _,solve=system(v)
    for s in u:
        out=solve(sum(1<<(11*i+10-t) for i in range(t+1) if (s^P[t])>>i&1))
        if out is not None:return s,out
def run():
    data=json.load(open('pair4x.json'))
    for t in (3,5,7):print(t,[lift(n,1020,t)for n in data['nets']])
    ns=bothnets()
    seen=set()
    for l in open('mirrorpair.txt'):
        if l.split()[2]!='226':continue
        for n in map(int,l.split()[:2]):
            if n in seen:continue
            seen.add(n)
            print(n,lift(ns[n],1020,5))
if __name__=='__main__':run()
