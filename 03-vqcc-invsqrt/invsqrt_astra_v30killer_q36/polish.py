# SPDX-License-Identifier: Apache-2.0
"""Commutation, exact affine identities, and directional cost accounting."""
from core import *
from affine_erase import find,rewrite,packed
from collections import Counter
import bisect
def label(c):
    boundary={};a=0
    for i,name,_ in c.tags:boundary[i]=name+'.forward'
    pos=next(i for i,op in enumerate(c.ops) if op[0]=='CUT')
    for j in range(len(c.tags)-2,-1,-1):
        a,n,_=c.tags[j]
        b=c.tags[j+1][0]
        boundary[pos]=n+'.reverse'
        pos+=len(c.rev(c.ops[a:b]))
    del c.ops[c.ops.index(('CUT',))]
    assert pos==len(c.ops)
    c.lines_by_stage={}
    c.boundary=boundary

def collapse(lines):
    out=[]
    for pos,line in lines:
        op,*args=line.split()
        if 'if' in args or op not in ('X','CX','CCX','CSWAP','Z','CZ','NEG'):
            out.append((pos,line,None,None));continue
        nw=0 if op in ('Z','CZ','NEG') else (2 if op=='CSWAP' else 1)
        w=set(args[-nw:] if nw else [])
        r=set(args if nw!=1 else args[:-1])
        if op=='CCX':args[:2]=sorted(args[:2])
        if op=='CZ':args.sort()
        line=' '.join([op]+args)
        for i in reversed(range(len(out))):
            _,old,s,t=out[i]
            if old==line:
                del out[i];break
            if s is None or t&r or s&w:
                out.append((pos,line,r,w));break
        else:out.append((pos,line,r,w))
    return out

def exact(lines,hits):
    # Check every proposed identity against all x in the zero transcript.
    # proof.py separately certifies that every conditioned interval rejoins.
    ops=[]
    for j,line in enumerate(lines):
        g,*args=line.split()
        if 'if' in args or g not in ('X','CX','SWAP','CCX','CSWAP','HMR'):continue
        ops.append((g,[int(a[1:]) for a in args if a.startswith('q')],hits.get(j)))
    invalid=set()
    N=3133452
    for first in range(1,N+1,262144):
        x=np.arange(first,min(first+262144,N+1),dtype=np.int64)
        w=[packed((x>>j)&1) for j in range(22)]+[0]*14+[packed(np.ones(len(x),dtype=np.uint8))]
        orig=w[:]
        for g,r,h in ops:
            if g=='X':w[r[0]]^=w[36]
            elif g=='CX':w[r[1]]^=w[r[0]]
            elif g=='SWAP':w[r[0]],w[r[1]]=w[r[1]],w[r[0]]
            elif g=='HMR':w[r[0]]=0
            else:
                a,b,z=r
                if g=='CSWAP':w[b]^=w[z]
                term=w[a]&w[b]
                w[z]^=term
                if h:
                    kind,idx,src=h
                    d=term if kind=='linear' else w[z]
                    for i in idx:d^=w[i]
                    if d:invalid.add(id(h))
                if g=='CSWAP':w[b]^=w[z]
        assert w==orig
    return {i:h for i,h in hits.items() if id(h) not in invalid}
def optimize(c,text,data):
    lines=text.splitlines()
    markers=c.lines_by_stage
    def name(i):return markers[max(j for j in markers if j<=i)]
    original=[(i,line) for i,line in enumerate(lines)]
    live=original
    while True:
        nxt=[(p,l) for p,l,_,_ in collapse(live)]
        if len(nxt)==len(live):break
        live=nxt
    active={i for i,_ in live}
    eliminated=Counter(name(i) for i,s in original if i not in active and s.split()[0] in ('CCX','CSWAP'))
    tt=[s for _,s in live]
    hits=find(tt)
    proposed=len(hits)
    hits=exact(tt,hits)
    data['affine_candidates_rejected']=proposed-len(hits)
    data['affine_rewrites']={str(i):dict(stage=name(live[i][0]),kind=h[0],taps=h[1],command=h[2]) for i,h in hits.items()}
    for h in data['affine_rewrites'].values():eliminated[h['stage']]+=1
    data['before_polish']=data['estimate']
    data['directional']={nm+'.'+direction:v-eliminated[nm+'.'+direction]
        for nm,live0,peak,fw,rv in data['stages'] for direction,v in [('forward',fw),('reverse',rv)]}
    data['estimate']=sum(data['directional'].values())
    data['eliminated']=dict(eliminated)
    print('post-pass',data['estimate'],dict(eliminated),flush=True)
    return rewrite(tt,hits)

