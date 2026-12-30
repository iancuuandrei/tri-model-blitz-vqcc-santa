from compressall import *
def sub(test,i,A,T,pr=True):
    K=[s for s in range(2,i+1) if s%2]
    F={str(j):P[j]^(P[min(K)]if j in K else 0)for j in range(2,i+1)if j!=3}
    target=F.pop(str(i))
    z=test.check(F,A,T or target)
    if z and pr:print('ok',i,A,z,flush=True)
    return z
def main():
    d=json.load(open('pair4x.json'))
    test=withall(d)
    for i in [6,4]:
        base=['a2','b2']
        rest=[x for x in test.aid if x not in base]
        for x in rest:
            sub(test,i,base+[x],None)
        for a,b in combinations(rest,2):
            if a[0]==b[0]:continue
            if sub(test,i,base+[a,b],None):break
    print(peak())
if __name__=='__main__':main()
