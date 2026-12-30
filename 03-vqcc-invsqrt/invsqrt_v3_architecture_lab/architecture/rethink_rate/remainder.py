"""Which prefixes suffice for a folded square plus a common phase bias?"""
from trits import *
def fold_units(t,f):
    z=[None]+[(((t>>(13-i))&1)^(i!=1)) for i in range(1,14)]
    rows=[]
    for i in range(1,13):
        a=sum((z[i]^z[j])<<(12+f-i-j) for j in range(i+1,min(14,13+f-i)))
        if np.any(a):rows.append(a)
    return (1024<<f)-sum(rows),rows
def envelope():
    t,h,m=intervals()
    active=np.load(A/'next/atlas.npz')['count']>0
    valid=(m>0)
    low=np.where(valid,h,99999).min(1)//3
    high=np.where(valid,h,-99999).max(1)//3
    assert np.all(low<=high)
    assert np.all(valid.sum(1)==high-low+1)
    return t,active,low,high
def search():
    t,active,lo,hi=envelope()
    data=[]
    for f in range(0,12):
        s,rows=fold_units(t,f)
        lower=np.where(active,(lo<<f)-s,-10**10)
        upper=np.where(active,((hi+1)<<f)-1-s,10**10)
        fail=[]
        for d in range(14):
            low=lower.reshape(1<<d,-1).max(1)
            high=upper.reshape(1<<d,-1).min(1)
            fail.append(int((low>high).sum()))
        first=fail.index(0)
        data.append(dict(f=f,rows=len(rows),min_prefix=first,conflicts=fail))
        print(f,len(rows),first,fail[3:12],flush=True)
    save('bias.json',data)
if __name__=='__main__':search()
