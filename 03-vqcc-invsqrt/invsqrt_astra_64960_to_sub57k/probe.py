from decisions import *
from prefix import anf
from itertools import combinations
s=samples()
B={f'v{j}':s[f'v{j}'] for j in range(6,-1,-1)}
B.update({f'w{j}':s[f's{j-9}']^1 for j in range(25,18,-1)})
def can(X,Y):
 key=sum(x<<i for i,x in enumerate(X))
 _,idx,inv=np.unique(key,return_index=True,return_inverse=True)
 return np.all(Y[idx][inv]==Y)
def explore():
 for w in range(25,19,-1):
    for j in range(6,-1,-1):
        a=[B[f'v{q}'] for q in range(6,j-1,-1)]
        for n in range(4):
            x=[B[f'w{w-r-1}'] for r in range(n) if w-r-1>=19]
            if can(a+x,B[f'w{w}']):
                print('w',w,'v',j, 'extra',n, 'anf',anf(a+x,B[f'w{w}'],3));break
        else:continue
        break
 for depth in range(1,5):
    for j in range(2,7):
        a=[B[f'v{q}'] for q in range(6,1,-1) if q!=j]+[B[f'w{w}'] for w in range(25,25-depth,-1)]
        e=anf(a,B[f'v{j}'],3)
        print('recover',depth,j,'possible',can(a,B[f'v{j}']),e)
 for k in range(2,5):
    for sub in combinations(range(2,7),k):
        a=[B[f'v{q}'] for q in range(6,1,-1) if q not in sub]+[B[f'w{w}'] for w in range(25,20,-1)]
        if all(can(a,B[f'v{j}']) for j in sub):
            print('shed',sub, 'deg', [next((u for u in range(1,6) if anf(a,B[f'v{j}'],u)!=None),None) for j in sub])
if __name__=='__main__':explore()

