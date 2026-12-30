from design import *
def rank(cols):
    piv={}
    def insert(z):
        while z:
            p=z.bit_length()-1
            if p not in piv:piv[p]=z;return
            z^=piv[p]
    for v,n in cols:
        for i in range(n):
            col=int.from_bytes(np.packbits((v>>i)&1,bitorder='little'),'little')
            insert(col)
    return len(piv)

def bound(kw):
    x=np.arange(1,65537,dtype=np.int64)
    k,n,q,d,g=inputx(x)
    D,t,rows=solve(g,d,record=True,**kw)
    f=kw.get('f',5)
    common=[(k,4),(q,7),(np.ones_like(k),1)]
    pre=common+[(g,15)]
    end=common+[(D,19)]
    mid=[]
    minbits=[]
    for i,(s,r) in enumerate(rows[1:]):
        w=5-i+10+f+kw['extra']
        mid.append((r,w))
        minbits.append(int(np.maximum(r,-r-1).max()).bit_length()+1)
    rb=rank(pre);re=rank(end);rr=rank(pre+end+mid)
    useful=rows[1:-1]
    sub=rank(pre+end+mid[:-1])
    print(kw,rb,re,rr,2*rr-rb-re,2*sub-rb-re,minbits,flush=True)
    return dict(pre=rb,end=re,all=rr,minimum=2*rr-rb-re,without_residual=2*sub-rb-re,widths=minbits)
if __name__=='__main__':
    for kw in [dict(extra=1),dict(extra=0),dict(extra=1,mode='joint'),dict(extra=1,f=6)]:bound(kw)

