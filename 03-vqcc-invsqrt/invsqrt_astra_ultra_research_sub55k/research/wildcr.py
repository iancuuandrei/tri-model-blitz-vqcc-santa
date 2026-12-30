# SPDX-License-Identifier: Apache-2.0
"""A complete word model of a shared continued-root front with a shifted
odd centre, truncated triangular square, signed high correction, one final
scale/phase quantization. Compare apples to apples at fixed R after propagation."""
from common import *
sys.path.insert(0,str(BASE/'work/key9'))
from numeric import M
def get_front(x):
    k,n,q,dr=M.norm_root(x)
    s,r=M.div1(q,dr)
    D=M.div2_dividend(s,k*0)
    return k,q,D
def rebase(q,D,m):
    delta=7-m
    t=q&((1<<delta)-1)
    h=((1<<delta)-1-2*t)<<17
    return q>>delta,D+h
def div2(x,m,mode='exact',pre=None):
    k,q,D=get_front(x) if pre is None else pre
    q,D=rebase(q,D,m)
    d=q*2+1
    if mode=='exact':
        P=(D<<(m+2))//d
    elif mode=='round':
        P=((D<<(m+2))+q)//d
    else:
        raise ValueError(mode)
    assert np.all((P>=-(1<<(25-m)))&(P<(1<<(25-m))))
    return k,d,P
def cols(n,cut):
    return [(i*2,i,i)for i in range(n)if i*2>=cut]+[(i+j+1,i,j)for j in range(1,n)for i in range(j) if i+j+1>=cut]
@lru_cache(None)
def square(n,cut):
    # Total rounded bias for the neglected columns under a uniform integer,
    # including the difference between a^2 and (a+1/2)^2.
    arr=np.arange(1<<n,dtype=I)
    tab=arr*arr
    below=sorted(set(cols(n,0))-set(cols(n,cut)))
    for w,i,j in below:
        tab-=(((arr>>i)&(arr>>j)&1)<<w)
    bias=(sum(1<<(w+int(i==j))for w,i,j in below)+2*((1<<n)-1)+1)
    return tab>>cut,(bias+2*(1<<cut))>>(cut+2)
@lru_cache(None)
def hi(n,t,deg,f):
    vals=[]
    # h^3 /2^51 and h^4 /2^77 in units of U. Negative branch uses
    # a signed two's-complement addend. Retain f fractional guard bits.
    for s in (1,-1):
        for j in range(1<<t):
            h=(2*j+1)<<(n-t-1)
            raw=((s*h**3)<<26)+(h**4 if deg==4 else 0)
            vals.append((raw+(1<<(76-f)))>>(77-f))
    return np.array(vals,I)
def correction(P,m,cut,t,deg,f,bias):
    n=25-m;a=P^(P>>31)
    sq,b=square(n,cut)
    h=hi(n,t,deg,f)
    idx=(a>>(n-t))|((P<0).astype(I)<<t)
    return (sq[a]+b+(h[idx]<<(25-cut-f))+bias)>>(25-cut)
def phase(k,Y,r,ystep=0):
    # Y in 2^(-36) turn units before applying the exponent
    if r==33:return (Y.astype(U)<<(k.astype(U)+28))
    w=((Y<<k)+ystep)>>1
    if r==32:return w.astype(U)<<29
    from wildpalette import quant
    return quant(w.astype(U))
def main(k,d,P,H,m,variant):
    U0=2*P+H
    num=((1<<27)+U0)<<m
    if variant in ('nearest','nearup'):num=num+(d>>1)
    if variant=='roundY':num=num+((d>>1)&np.where(k, -1, 0))
    return num//d
def shape(m):
    # bias in units of U / 4 includes rounding of the missing fractional column.
    for mode in ('exact','round'):
        for cut,t,deg,f in ((20,9,4,3),(21,8,4,2),(22,7,3,2),(23,6,3,1)):
            for bias in ([8,9,10,11,12]if mode=='exact' else [4,5,6,7,8]):
                for variant in ('roundY','nearest','down'):
                    yield mode,cut,t,deg,f,bias,variant
def scan(m):
    configs=list(shape(m))
    pairs={key:[Check(),Check()] for key in configs}
    extrema=[1<<30,-(1<<30)]
    for x in chunks(65536):
        geo=get_front(x);tup=ref(x)
        for mode in ('exact','round'):
            k,d,P=div2(x,m,mode,geo)
            extrema=[min(extrema[0],int(P.min())),max(extrema[1],int(P.max()))]
            for key,rs in pairs.items():
                mode0,cut,t,deg,f,bias,variant=key
                if mode!=mode0:continue
                h=correction(P,m,cut,t,deg,f,bias<<(23-cut))
                y=main(k,d,P,h,m,variant)
                for i,r in enumerate((32,33)):
                    rs[i].update(x,phase(k,y,r,int(variant!='nearest')),tup)
    out=[]
    for key,checks in pairs.items():
        out.append(dict(config=key,cols=len(cols(25-m,key[1])),R32=checks[0].result(32,1),R33=checks[1].result(33,1)))
    for r in ('R32','R33'):
        for cut in (20,21,22,23):
            row=max((v for v in out if v['config'][1]==cut),key=lambda v:v[r]['min_margin'])
            print(m,r,row['config'],row['cols'],row[r]['failures'],row[r]['min_margin'],row[r]['min_x'],row[r]['rotation_eq'],flush=True)
    write(f'wildcr{m}',dict(m=m,shared='Root7 and DIV1 up to bit -15. Recenter using signs.',extrema=extrema,
                             parameter_order=['div2','cut','cube_address_bits','degree','cube_guards','bias_quarters','rounding'],trials=out))
if __name__=='__main__':scan(int(sys.argv[1]))
