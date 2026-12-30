# SPDX-License-Identifier: Apache-2.0
"""Explore injective tags on the 255 saturated histories for DD7."""
from dd_grid import *
from itertools import permutations
def info(tag):
    choices=json.loads((BASE/'receipts/dd64_nomark.json').read_text())['trials']
    return next(v for v in choices if v['tag']==tag)
def checklow(q,k,D,x,h,desc,omit=False,octant=None):
    coeff=np.array(desc['fit']['mods'],I)
    P,o=signed(q,D,1,9,True)
    H=h[(P>>7)+2048];u=2*P+H
    y,r=turn(q,u,7,desc['fifth'],27);W=word(y,k,25,desc['start'])
    if octant is None:
        octant=offset(x)
        if omit:octant[x==4]=0
    e=((W<<28)+(octant.astype(U)<<61)+subset_sum(W,coeff).astype(U)-refs()[x-1,0]).view(I)
    live=(u>=-(1<<19))&(u<1<<19)&((u^P)>=0)&(y>=1<<25)&(y<1<<26)
    correct=((x==4)&(octant==1))|((k!=9)|((y>>24&1)==(x<=7)))
    slack=refs()[x-1,1].view(I)-np.abs(e)
    valid=np.where(live&correct,slack,-(1<<61))
    return valid,P,u,y,r
def one(desc,h):
    x=np.arange(1,256,dtype=I);q,k,D=rawsmall(x);d0=int(desc['fit']['min_margin'])
    states=[]
    for a in range(16):
        z,p,u,y,r=checklow(q,k,D^a,x,h,desc,True)
        states.append(z)
    M=np.array(states);target=d0 if d0>0 else 1;masks=M>=target
    records={}
    for s in (7,8,9):
        records[s]=[dict(m=i,fails=(np.flatnonzero((k==s)&~ms)+1).tolist())for i,ms in enumerate(masks[:4])]
    # Also list each accessible key in ordinary D units.
    bydist=[]
    for a in range(-6,7):
        z,p,u,y,r=checklow(q,k,D+a,x,h,desc,True)
        bydist.append(z>=target)
    bydist=np.array(bydist)
    untagged=[]
    for j in range(4,16):
        i0=j-1;i1=4*j-1;i2=16*j-1
        assert D[i0]==D[i1]==D[i2]
        possible=np.flatnonzero(bydist[:,i0])-6
        options=[(int(u),int(v))for u in possible if u for v in np.flatnonzero(bydist[:,i1])-6 if v and u!=v]
        if not options:untagged.append(j)
    noalt=[int(j+1) for j in range(63) if np.count_nonzero(bydist[:,j])<2]
    choices=[]
    for p8,p9 in permutations(range(1,8),2):
        bad=(np.flatnonzero(((k==8)&~masks[p8])|((k==9)&~masks[p9]))+1).tolist()
        choices.append((len(bad),p8,p9,bad))
    print(desc['tag'],'min',sorted(choices)[:2],'no triple',untagged,'immobile',noalt,'k8',records[8][1]['fails'],'k9',records[9][2]['fails'])
    return dict(tag=desc['tag'],threshold=target,unmarked=d0,choices=sorted(choices)[:6],records=records,missing=untagged,single=noalt,
           allowed_changes=[(np.flatnonzero(bydist[:,j])-6).tolist() for j in range(63)],affine_masks=M[:4,:63].tolist())
def run():
    data=[]
    for item in json.loads((BASE/'receipts/dd64_nomark.json').read_text())['trials']:
        if item['fit']['failures']:continue
        D,c,s,b,a,f=map(int,item['tag'][1:].split('_'));h=golden(D,c,s,b)
        data.append(one(item,h))
    write('dd64_mark_tests',dict(tests=data))
if __name__=='__main__':run()
