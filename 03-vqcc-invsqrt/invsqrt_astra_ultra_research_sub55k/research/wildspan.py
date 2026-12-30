# SPDX-License-Identifier: Apache-2.0
"""Align the data, debt and low-word taps across a change of prefix width."""
from wildcells import *
def graphs():
    lines={}
    for t in (16,15,14,13):
        for j in (4,5):
            f=BASE/f'receipts/wh_{t}_mc{j}.log'
            if not f.exists():continue
            val=[list(map(int,k.strip().split()[1:]))for k in f.read_text(encoding='utf-8-sig').splitlines()if k.startswith('solution')]
            if val:lines[t]=val[0];break
    return lines
def export():
    v,u,r,y=live()
    def val(i):return (v>>i)&1
    data={}
    def add(key,a):data[key]=pack(a&1)
    add('unit',v*0+1)
    for i in range(7):add(('v',i),v>>i)
    for i in range(13,20):add(('U',i),u>>i)
    for i in range(19,23):add(('init',i),r[16]>>i)
    for t,g in graphs().items():
        add(('Y',t),y[t]);add(('F',t),y[t]^y[t+1])
        for i in range(t+1,23):add(('r',t,i),r[t-1]>>i)
    high=[pack((r[t]>>23)&1)for t in range(16,12,-1)]
    H=high[0]^high[1]^high[2]^high[3]
    def trial():
        a=Lin(0,True)
        for k,r in data.items():a.add(r,k)
        ok=[int(a.answer(z)!=None)for z in high]
        print('span',len(a.b),ok,'all',a.answer(H),'last3',a.answer(H^high[0]),flush=True)
    trial()
    for t,g in graphs().items():
        k,n,*x=g
        assert t==k
        A=[val(i)for i in range(8-n,7)]+[(r[t]>>22)&1]
        assert len(A)==n
        def lin(mask):
            a=0
            for i,z in enumerate(A):
                if mask>>i&1:a=a^z
            return a
        for j in range(3):
            a=lin(x[2*j])&lin(x[2*j+1])
            A.append(a);add(('hidden',t,j),a)
        a=lin(x[-1])^(x[-1]>>len(A))
        for j in range(x[6]):
            b=lin(x[7+2*j])&lin(x[8+2*j])
            add(('final',t,j),b);a^=b
        assert np.all(a==(y[t+1]^y[t])),(t,g)
    trial()
    for i,h in enumerate(high):data['top'+str(i)]=h;trial()
if __name__=='__main__':export()
