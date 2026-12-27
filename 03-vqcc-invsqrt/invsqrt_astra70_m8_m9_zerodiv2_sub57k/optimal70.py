# SPDX-License-Identifier: Apache-2.0
"""Exact discrete interval radii and information bounds. No center-generation cost credit."""
from fractions import Fraction
from math import sqrt,isqrt
from pathlib import Path
import json
L=1<<20;N=3133452;H=(1<<22)-4
def coverage(m,ratio,strict=False):
 # Greedily cover the longest admissible next interval. Outside [L,N] the
 # normalized support contains exactly the multiples of four.
 a=L;bins=[]
 while a<=H and len(bins)<(1<<m):
    b=min(H,(a*ratio.numerator-int(strict))//ratio.denominator)
    if b>N:b=b&~3
    if b<a:break
    bins.append((a,b));a=b+(1 if b<N else 4)
 return a>H,bins
def minimax(m):
 den=1<<60;lo=den;hi=den*2
 while hi>lo+1:
    mid=(hi+lo)//2
    if coverage(m,Fraction(mid,den))[0]:hi=mid
    else:lo=mid
 ok,pairs=coverage(m,Fraction(hi,den));assert ok
 r=max(Fraction(b,a) for a,b in pairs)
 ok,pairs=coverage(m,r);assert ok
 strict,near=coverage(m,r,True);assert not strict
 return dict(bins=len(pairs),exact_ratio=str(r),last_covered_strict=near[-1][1],
             radius_cr=(sqrt(float(r))-1)/(sqrt(float(r))+1),
             radius_dd=float((r-1)/(2*(r+1))),partition=pairs)
def fixed(m,direct):
 s=1<<(9-m);off=(3 if direct else 2)*s*s-1
 changed=0;worst=0;maxspan=0;bin0=None;delta=[1<<40,-(1<<40)]
 for q in range(1<<m,2<<m):
    a=(2*q+1)*s;start=max(L,(a-s)**2-off)
    last=min(H,(a+s)**2-off-1) if q+1!=(2<<m) else H
    if start>N:start=(start+3)&~3
    if last>N:last=last&~3
    if q>(1<<m):
        # Exact threshold from equal normalized residuals.
        l=a-2*s
        raw=(2*l*a)**2//((l+a)**2) if not direct else 2*l*l*a*a//(l*l+a*a)
        assert raw+1==(a-s)**2-off
        for n in range(start,(a-s)**2):
            if n<=N or not(n&3):changed+=1
    for z in [start,last]:
        worst=max(worst,abs(1-sqrt(z)/a) if not direct else abs(1-z/(a*a))/2)
    delta=[min(delta[0],start-a*a),max(delta[1],last-a*a)]
    count=min(last,N)-start+1
    if count>maxspan:maxspan=count;bin0=[q,start,min(last,N)]
 return dict(m=m,dd=direct,offset=off,changed_distinct_mantissas=changed,max_radius=worst,
             delta=delta,max_k0_rows=maxspan,k0_witness_bin=bin0,
             required_sign_and_digits=(maxspan-1).bit_length(),required_rows_after_sign=(maxspan-1).bit_length()-1)
if __name__=='__main__':
 result={}
 for m in (8,9):
    result[m]=dict(free_centers=minimax(m),fixed=[fixed(m,d) for d in (0,1)])
    print(m,{k:v for k,v in result[m]['free_centers'].items() if k!='partition'},result[m]['fixed'])
 # Test strict separation of adjacent legal x at common k=0, using exact ticks.
 def interval(x):
    rs=isqrt((1<<130)//x);t=(rs+1)>>1;tol=rs>>25;return t-tol,t+tol
 last=interval(L)[0];gap=1<<63;x0=0
 for x in range(L+1,N+1):
    a,b=interval(x)
    if last-b<gap:gap=last-b;x0=x
    last=a
 assert gap>0
 result['min_tick_gap']=gap;result['gap_pair']=[x0-1,x0]
 print('minimum k0 gap',gap,x0)
 Path('breakpoints.json').write_text(json.dumps(result,indent=2)+'\n')
