# SPDX-License-Identifier: Apache-2.0
"""Isolate the Toffoli objective by retaining thermometer bits and more swap products."""
import json,subprocess,hashlib
from pathlib import Path
from fuse import Compact,record,runroot,divider,make,save
from compact import butterfly,angles
from nativepack import encode
from streamroute import stream
def thermometer(c):
    c.mark='normalize'
    P=[None]+c.take(10)
    X=c.x
    c.xor(1^X[20]^X[21],P[1])
    for j in range(2,11):
        c.multi_and([P[j-1],1^X[23-2*j],1^X[22-2*j]],P[j])
    for a,b,sel in butterfly():
        w=P[sel[0]]
        fan=sum(P[j] for j in sel[1:])
        c.xor(fan,w)
        for t in (0,1):c.swap(w,X[2*a+t],X[2*b+t])
        c.xor(fan,w)
    K=[P[1<<j] for j in range(4)]
    for j in range(3):c.xor(sum(P[t] for t in range(2<<j,11,1<<j)),K[j])
    # Undo the affine flag basis symbolically so thresholds are free at readout.
    views=list(P)
    for j in range(2,-1,-1):
        for t in range(2<<j,11,1<<j):views[1<<j]^=views[t]
    c.thresholds=views[1:]
    record(c,'thermometer',K=K,n=X)
    return K

def initial(c):
    c.mark='reflect'
    x=c.x;f=c.take(6)
    for v in x[:10]:c.xor(1,v)
    u=x[9]^x[8]^1
    v=x[9]^x[7]^1
    w=x[9]^x[6]^1
    c.xor(1,f[0])
    c.tmp_and(x[21]^1,u,f[2])
    c.tmp_and(f[2],v,f[3])
    c.xor(f[3],f[2])
    c.mirror(lambda out:out.ccx(f[3],w,f[2]))
    for j in range(1,6):c.xor(x[21],f[j])
    D=[1]+c.take(12)
    for s,t in zip(x[10:],D[1:]):c.xor(s,t);c.xor(t,s)
    c.drop(x[11:])
    c.add([0]*11,x[:11],f[5]^1)
    for v in x[11:]:c.free.remove(v)
    for j in range(10,22):
        a,b=D[j-9],(-1536**2>>j)&1
        if j<21:
            c.tmp_and(a^b,x[j]^b,x[j+1])
            c.xor(b,x[j+1])
        c.xor(a^b,x[j])
    return D,f+x
def costbuild(width):
    c=Compact(width)
    K=thermometer(c)
    D,W=initial(c)
    q=runroot(c,D,W,25,2,0)
    Y,R,bills=divider(c,q,D,9,25,2,25,W,0)
    Y+=c.take(1);c.xor(1,Y[-1])
    stream(c,Y,K)
    return c
def main():
    fit=json.loads(Path('n9_6_25_2_25_25_-1_0_0_0_33.json').read_text())
    sweep=[]
    best=None
    for width in range(60,84):
        c=costbuild(width)
        val=c.stats()
        val['score']=val['Q']*(val['toffoli']+fit['charge'])
        val['held']=c.events[-1]['held']
        sweep.append(val)
        print(width,val['Q'],val['held'],val['toffoli'],round(val['score'],2),flush=True)
        if val['toffoli']<=1150 and best is None:best=c
    assert best
    Path('lowtof_prices.json').write_text(json.dumps(sweep,indent=2))
    save(best,fit,'lowtof')
    raw=encode('lowtof.kmx')
    Path('lowtof.kmb').write_bytes(raw)
    s=subprocess.check_output(['.\\proof.exe','lowtof.kmx','lowtof.tsv','lowtof.raw'])
    Path('lowtof_proof.json').write_bytes(s)
    assert Path('lowtof.raw').read_bytes()==Path('n9_6_25_2_25_25_-1_0_0_0.raw').read_bytes()
    print('MATCH',hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
