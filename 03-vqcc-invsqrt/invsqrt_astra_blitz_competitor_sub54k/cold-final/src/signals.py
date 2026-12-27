# SPDX-License-Identifier: Apache-2.0
from net import *
@lru_cache(None)
def program():
    # The leading signs depend only on divisor and the arithmetic prefix.
    # Enumerate each relevant interval via every possible top 12 bits of U.
    div=np.arange(128,dtype=np.int64)
    d=2*div+257
    bound=((1<<27)//(d-1))+20
    D=np.arange(-2048,2048)
    # The smallest trial subtraction is at position 10.
    D=D[::4]
    v,j=np.nonzero(np.abs(D[None,:]*256)<=bound[:,None]+1023)
    w=(1<<27)+256*D[j]
    s={}; z={}
    for t in range(18,9,-1):
        s[t]=(w<0).astype(np.int64)
        z[t]=(w>>23)&1
        w-=(1-2*s[t])*((257+2*v)<<t)
    val={f'v{j}':a for j,a in enumerate(bits(v,7))}
    val.update({f's{j}':s[j] for j in s})
    val.update({f'h{j}':z[j] for j in z})
    def high(i,j=6):return [f'v{m}' for m in range(j,i-1,-1)]
    def sy(i,j=16):return [f's{m}' for m in range(j,i-1,-1)]
    tab={}
    def add(name,names,y):
        try:
            p=spec([val[i] for i in names],y)
            tab[name]=names,p
            if __name__=='__main__':print(name,names,len(p[0]),cost(p),len(p[1]),flush=True)
        except ArithmeticError as ex:
            if __name__=='__main__':print(name,str(ex))
    add('a',high(3)+['h16'],s[16])
    add('b',high(2)+['h15'],s[16]^s[15])
    add('c',high(3)+['h14'],s[15]^s[14])
    add('d',high(2)+['s13'],s[14])
    add('y6',high(1)+['s12'],s[13])
    if __name__=='__main__':add('y7',high(0)+['s11'],s[12])
    add('y4',high(2)+['s13'],s[15])
    add('y3',high(5)+['s15'],s[16]^val['v6'])
    add('y5',high(2,4)+['s16','s15','s13'],s[14]^val['v5'])
    add('v4',sy(12)+['v3'],val['v4'])
    add('v3',sy(11)+['v2'],val['v3'])
    add('v5',sy(13)+['v4'],val['v5'])
    add('v6',sy(14)+['v5'],val['v6'])
    add('y5r',high(2)+['s13'],s[14])
    return tab
if __name__=='__main__':program()

