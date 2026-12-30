# SPDX-License-Identifier: Apache-2.0
"""Retarget the PRE split to the propagated 255-address domain. Uses the
same three carry taps on the first branch and one on the second."""
from common import *
import subprocess,struct
def lines(id):
    a=BASE/f'scratch/wca{id}.bin'
    dt=np.dtype([('x','<i4'),('P','<i4'),('D','<i4'),('ctl','<u4'),('W0','<u8'),('W1','<u8'),('s0','<i8'),('s1','<i8'),('U','<i4'),('q','<u1'),('k','<u1'),('oct','<i1'),('pad','<i1')])
    c=np.memmap(a,dtype=dt,mode='r')[:255]
    assert np.all(c['x']==np.arange(1,256))
    t=(c['D'].astype(I)&0x3ffff)|((c['q'].astype(I)&127)<<18)
    C=[(1<<255)-1]+[int.from_bytes(np.packbits(t>>j&1,bitorder='little'),'little')for j in range(25)]
    p=C[0]^C[18];b=C[9]^p
    for i in range(7):
        a=C[10+i]^p;v=C[19+i]
        b^=(b^a)&(b^v);C.append(b)
    return C
def command(name,args,log):
    with open(BASE/'receipts'/log,'x') as out:
        r=subprocess.run([str(BASE/f'scratch/{name}.exe'),*map(str,args)],stdout=out,check=True)
    print(name,log,(BASE/'receipts'/log).read_text().splitlines()[-1],flush=True)
def go(id=1):
    X=lines(id)
    label=f'wpre{id}';s=BASE/'scratch'
    f=s/(label+'.bin');a=s/(label+'_split.txt');b=s/(label+'_eight.txt');c=s/(label+'_order.txt')
    blob=b''.join(z.to_bytes(32,'little')for z in X)
    if f.exists():assert f.read_bytes()==blob
    else:f.write_bytes(blob)
    if not a.exists():command('tree65c',[f,a,25],label+'_split.log')
    assert (BASE/f'receipts/{label}_split.log').read_text().count('scanned')==1
    if not b.exists():command('leaf65c3',[f,a,b,108,132],label+'_eight.log')
    assert (BASE/f'receipts/{label}_eight.log').read_text().count('tried')==1
    T=sorted(set(tuple(map(int,z.split()))for z in b.read_text().splitlines()))
    print('options',len(T),T[:5],flush=True)
    assert T
    with c.open('x')as dst:
        for i in T:print(*i,file=dst)
    write(label,dict(records=T,inputs=sha(f),split=sha(a),annihilators=sha(b),ordered=sha(c)))
if __name__=='__main__':go(*map(int,sys.argv[1:]))
