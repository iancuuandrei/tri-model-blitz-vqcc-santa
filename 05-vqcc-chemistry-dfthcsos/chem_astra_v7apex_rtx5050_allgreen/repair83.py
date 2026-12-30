# SPDX-License-Identifier: Apache-2.0
"""Recover the one-body half of a quad straddling addresses 75 and 76.
The two-body words, weights and all fully legal chains remain untouched.
"""
import json
from structured import *
from orientation import planted_shift,pure
from physics import HERE,Raw,decode,unpack,digest,savejson
from grouped import y_of,prices1
from cotrain import read_grid,save_grid
from endgame import LogCPU
from finish83 import finish
def repair(raw,m):
    src='recoverq'+str(m);name='Ds'
    x,w,o,tree,meta=read_grid(name,src)
    assert meta['m']==m and meta['L']==12
    nf=meta['nf'];head=14-nf
    original=x.copy()
    off=planted_shift(len(x));H=raw.base-unpack(o.ravel()@y_of(decode((x^off)[76:],tree),w))
    g,h=prices1((x^off)[:76],H,tree)
    bad=[]
    for k in range(head+1,15):
        synd=check_syndromes(x[:,k*5-5:k*5],x[:,k*5:k*5+5])
        ix=np.argwhere(synd.any(2))
        if len(ix):
            assert ix.tolist()==[[4,2]]
            bad.append(k)
    for i,width in enumerate(split_rank(m)):
        # XOR of each quartet on node j must equal that on the chain anchor.
        sl=np.arange(head*5+i,75,5)
        v=x[[68,69,76,77]][:,sl]&63
        row=np.bitwise_xor.reduce(v,axis=0)
        lowmask=(1<<(6-width))-1
        for t,col in enumerate(sl[1:],1):
            target=int(row[0]^v[2,t]^v[3,t])
            if row[t]==row[0]:continue
            u=BIN[(BIN&lowmask)==(v[0,0]&lowmask)]
            a=np.stack((u,u^target))
            shift=VAL[a]-VAL[v[:2,t],None]
            loss=(shift*(shift*h[[68,69],col,None]+g[[68,69],col,None])).sum(0)
            x[[68,69],col]=EXT[a[:,loss.argmin()]]
    check_quad(x,m,nf)
    assert np.array_equal(x[76:],original[76:])
    pure(x^off)
    log=LogCPU(HERE/'runs'/name/f'border{m}')
    log('bridge',affected=bad,rows_changed=np.flatnonzero((original!=x).any(1)))
    r=save_grid(log,x,w,o,tree,meta,raw,tag='boundary_repaired',source=src)
    assert abs(r['e2_mHa']-json.loads((log.path.parent/src/'report.json').read_text())['e2_mHa'])<1.e-7
    finish(raw,name,f'border{m}',f'recheckq{m}',90)
if __name__=='__main__':
    raw=Raw();raw.dual()
    for m in (22,18,16):repair(raw,m)
