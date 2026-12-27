# SPDX-License-Identifier: Apache-2.0
"""Recover the actual factor projections, including T holes in terminal return."""
import csv,json,itertools,collections,bisect
from array import array
from pathlib import Path
from bind import dump
from collections import Counter,defaultdict
def gs():
    aa=array('Q');bb=array('Q');op=array('i');tt=array('b')
    with open('gates.csv') as f:
        for r in csv.DictReader(f):
            aa.append(int(r['form_x'],16));bb.append(int(r['form_y'],16));op.append(int(r['op']));tt.append(int(r['t']))
    return aa,bb,op,tt
def reduce(v):
    piv={}
    for x in v:
        while x:
            h=x.bit_length()
            if h in piv:x^=piv[h]
            else:piv[h]=x;break
    for i in sorted(piv):
        for j in piv:
            if j>i and piv[j]>>(i-1)&1:piv[j]^=piv[i]
    return tuple(sorted(piv.values()))
K=json.load(open('source/tower_terms.json'))['terms']
assert all(x==y for x,y,z in K)
def solve(z,mask):
    p={}
    for a,b in zip(mask,z):
        while a:
            i=a.bit_length()
            if i not in p:p[i]=(a,b);break
            x,y=p[i];a^=x;b^=y
        else:
            if b:return
    if len(p)<12:return
    return tuple(p[i][1] for i in sorted(p))
def test(i):
    if any(v!=49 for v in tt[i:i+42]):return False
    return solve(aa[i:i+42],[x for x,y,z in K]) and solve(bb[i:i+42],[x for x,y,z in K])
def init():
    global aa,bb,op,tt,calls
    aa,bb,op,tt=gs()
    calls=list(csv.DictReader(open("callmap.csv")))
    for r in calls:
        for x in ('id','raw_lo','raw_hi','t0','t1','direct'):r[x]=int(r[x])
if __name__=='__main__':
    init()
    z=Counter()
    for r in calls:
        if r['direct'] and r['kind']=='K12':z[r['caller'],bool(test(r['t0']))]+=1
    print(z)
    after=0
    for r in calls:
        if r['stage']=='terminal_return':
            i=r['raw_lo']-317
            hits=[t for t in range(26)if test(i-t)]
            if hits!=[after]:
                print(r['id'],i,hits)
                if hits:after=hits[0]
