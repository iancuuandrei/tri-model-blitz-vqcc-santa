# SPDX-License-Identifier: Apache-2.0
"""A local three-level rounding code on two fine and two coarse positions.
Only three phase sites are used, with signed coarse weights +1,+1,-1 modulo four.
There is no global radix conversion. Fits are upper bounds for fixed labels."""
from cube_base import make as cube_table
from bus import express
from angle_lp import *
import itertools
from collections import Counter
def src(name='cube3'):
    w=cube_table(6)
    d=json.loads((BASE/f'receipts/{name}_basis.json').read_text())['model']
    path=BASE/f'scratch/trit65_{name}.bin'
    dt=np.dtype([('W','<u8'),('e','<i8'),('y','<u4'),('k','u1'),('a','i1')])
    if not path.exists():
        a=path.with_suffix('.partial');pick=Check()
        with a.open('xb') as f:
            for x in chunks(65536):
                h=w[x-1];t=np.empty(len(x),dtype=dt)
                k=h['k'].astype(I);t['k']=k
                q=h['q'].astype(I);u=h['U'].astype(I)
                y,_=main(q,u^express(h,d['taps']));t['y']=y
                m=observable(y,k);kc=np.minimum(k,7)
                m=(m&-2)|((y^kc^(kc>>1))&1)
                t['W']=m;t['a']=h['oct']
                T0=(t['W']<<28)+(t['a'].astype(U)<<61)
                t['e']=((T0-refs()[x-1,0]).view(I)-(m&3)*(1<<28))
                pick.update(x,T0+subset_sum(t['W'],d['fit']['mods']).astype(U));t.tofile(f)
        chk=pick.result(33,1);assert chk['failures']==0 and chk['min_margin']==d['fit']['min_margin']
        print('base check',chk['min_margin'],flush=True)
        a.replace(path)
    return np.memmap(path,mode='r',dtype=dt)
def labels(d,rule):
    mark,pat,m1,maxk=rule
    w=d['W'];A=((w>>2)&((1<<29)-1))
    H=(w>>31)&3;k=d['k'].astype(I)
    y=d['y'].astype(I)
    low=(w&3).astype(I)
    if mark!=0:
        q0=(y>>((-k)&3))&1
        if mark==1:low=(low&2)|(q0^(k>>1&1))
        if mark==2:low=(low&2)|q0
        if mark==3:low=y&3
        if mark==4:low=(low&2)|(y&1)
        if mark==5:low=(low&2)|((y^k^(k>>1))&1)
    t=np.array(pat,U)[low]
    co=np.array((0,m1,3,4),U)[H]
    # The two signed high digits contribute H exactly modulo 4.
    q=np.where(k<=maxk,t,co)
    assert np.all((((q&1)+(q>>1&1)-(q>>2&1))&3)==H)
    return A|(q<<29)
def pool(t):
    d=json.loads((BASE/'receipts/cube3_basis.json').read_text())['model']['fit']['mods']
    c=np.empty(N,I)
    for x in chunks(65536):
        y=x-1;a=t[y]
        c[y]=refs()[y,1].view(I)-np.abs(a['e']+((a['W']&3).astype(I)<<28)+subset_sum(a['W'],d))
    sel=list(range(512))
    for f in range(4):
        for k in range(4):
            keep=np.flatnonzero((((t['W']&3)==f)&(t['k']==k)))
            sel.extend(keep[worst_rows(c[keep],35)])
    return np.unique(sel)
def candidates():
    for q in (0,1,2,3,4,5):
        for pats in itertools.product((0,5,6),repeat=4):
            if len(set(pats))!=3:continue
            if pats.index(6)<pats.index(5):continue
            for b in (1,2,7):
                for k in (3,4,5):yield q,pats,b,k
def run():
    t=src();yt=refs()[:,1].view(I)
    ids=pool(t);cur=t[ids];a=cur['e'];b=yt[ids];order=[]
    print('training',len(ids))
    for L in candidates():
        try:z=solve_lp(labels(cur,L),a,b,32)
        except (ValueError,RuntimeError):continue
        order.append((z['upper'],L))
    print('top screen',len(order),sorted(order,reverse=True)[:4],flush=True)
    tested=[];goal=-1.e13
    for z,L in sorted(order,reverse=True):
        if z<=goal:break
        q=solve_lp(labels(t[ids],L),t['e'][ids],yt[ids],32)
        if q['upper']<=goal:continue
        W=np.empty(N,U)
        for x in chunks(65536):W[x-1]=labels(t[x-1],L)
        k=full_fit(W,t['e'],yt,32,ids)
        ids=np.unique(np.r_[ids,[i[0]-1 for i in k['dual']]])
        goal=max(goal,k['min_margin']);tested.append(dict(rule=L,fit=k))
        print('trial',L,k['min_margin'],k['failures'],flush=True)
        if len(tested)>=24:break
    write('trit65',dict(scope='W32,W31 and two adjacent low bits, R32, unsigned bounded lifts',rows=N,candidates=len(order),best_screen=sorted(order,reverse=True)[:20],separated=tested))
if __name__=='__main__':run()
