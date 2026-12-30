# SPDX-License-Identifier: Apache-2.0
"""Derive the two pre-division cofactors from the selected classification support."""
from wildpre import *
def val(X,m):
    v=0
    for j,u in enumerate(X):
        if m>>j&1:v^=u
    return v
def h1(id=1,start=0,stop=3,cut=40,cap=23):
    X=lines(id)
    label=f'wpre{id}';s=BASE/'scratch'
    vals=(s/(label+'_order.txt')).read_text().splitlines()
    A=[list(map(int,k.split())) for k in vals[start:stop]]
    blob=b''
    for h,l,a,b,s0,t in A:
        H=val(X,l)^(val(X,a)&val(X,b))
        assert H.bit_count()==h
        ids=[j for j in range(255)if H>>j&1]
        assert ids[:51]==[0,1,2]+list(range(15,63)) and (val(X,s0)&val(X,t)&~H)==4095<<3
        blob+=b''.join(sum(((v>>i)&1)<<j for j,i in enumerate(ids)).to_bytes(24,'little')for v in X[:27])
    tag=f'{label}_try{start}_{stop}_{cut}_{cap}'
    f=BASE/f'scratch/{tag}.bin'
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
    log=BASE/f'receipts/{tag}.log'
    if log.exists():assert 'steps ' in log.read_text()
    else:command('wildleaf',[f,len(A),27,51,cut,cap],tag+'.log')
    data=(BASE/f'receipts/{tag}.log').read_text()
    if 'answer 'not in data:return
    ind=int(data.split('answer ')[1].split('row ')[1].split()[0])
    h,l,a,b,s0,t=A[ind]
    z,f,v,u,w=map(int,data.split('answer ')[1].splitlines()[0].split())
    h1=val(X,z)^(val(X,f)&(val(X,v)^(val(X,u)&val(X,w))))
    H=val(X,l)^(val(X,a)&val(X,b))
    assert h1&H==((1<<63)-1)^(4095<<3)
    d=dict(fi=[l,a,b],h0=[s0,t],h1=[z,f,v,u,w],carry=1,profile=[h,255-h],i=start+ind,log=tag+'.log')
    print(d)
    write(label+'_hit',d)
if __name__=='__main__':h1(*map(int,sys.argv[1:]))
