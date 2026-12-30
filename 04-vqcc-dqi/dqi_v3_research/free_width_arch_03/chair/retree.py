# SPDX-License-Identifier: Apache-2.0
"""Reoptimize the entire tree with the measured unit-child kernels.
Keep the explicit-access model separate from direct nonlinear generation."""
from common import *
from gauge_tree import pair,ag,optimum
def immediate(i,b):
    # i->i+1 consumes the old pair and must write n further coefficients.
    n=2*(b-i-1)
    assert n>=2
    cross=ag.crossings(n)
    if i==18:
        # Keep the second coefficient in the initial scale. Relative to the
        # row ledger (147 T) the prepared two-word packet costs 33 extra.
        return 33+12+42*n+108*cross+42*(min(n,i+1)+1)
    return 2*(126+42*n+54*cross)+42*(min(n,i+1)+2)
def optimize(q,ranks,access,unroll=1,surcharge=0):
    dp={(i,i+1):(0,[],1) for i in range(18,35)}
    count=0
    for length in range(2,18):
        for i in range(18,36-length):
            b=i+length
            options=[]
            for k in range(i+1,b):
                if 2<=k-i<=unroll:continue
                a,sa,na=dp[i,k];c,sc,nc=dp[k,b]
                grant=0
                if k==i+1:
                    base=immediate(i,b)
                else:
                    base=pair(i,k,b)*42
                    if access:
                        w=ranks[i,k]
                        n=min(i+1,2*(b-k))
                        grant=max(0,w['H_all']+w['extra_D_prefix'][n]-q)
                if k-i==3:grant+=surcharge
                options.append((a+c+base+grant,sa+[(i,k,b,base,grant)]+sc,na*nc))
            best=min(options)
            dp[i,b]=best[0],best[1],sum(o[2] for o in options)
    fee,chosen,ways=dp[18,35];T=2*(28725+fee)
    return dict(q=q,unroll=unroll,forms=ways,tree=chosen,unit_nodes=sum(k==i+1 for i,k,*_ in chosen),
        unresolved=sum(k>i+1 for i,k,*_ in chosen),extra_included_each=sum(v[-1] for v in chosen),
        T=T,B=whole3(T,q),room_290_T=budget3(q,290)-T,room_300_T=budget3(q,300)-T)
def main():
    v=rec3('serial')['VERIFIED']
    tab={(a['i'],a['k']):a for a in v['ranks']}
    g=rec3('fusion')['VERIFIED'];h=rec3('cascade')['VERIFIED']
    assert 147*2+864+1080+immediate(18,20)==g['now_T_each']
    core=147*2+864+1080+1269
    assert core+immediate(18,21)+immediate(19,21)==h['cohorts']['weighted']['forward_T']
    out={}
    for mode in ('free_long','separate_H_D'):
        opts=[optimize(q,tab,mode!='free_long') for q in range(889,1151)]
        x=min(opts,key=lambda x:x['B'])
        assert x['forms']==35357670 and x['q']==889
        out[mode]=x
        print('PROJECTED tree with measured unit steps',mode,x)
    assert out['free_long']['T']==80868
    # When a left block up to size p has no cheaper fused primitive, expand
    # it into consecutive unit steps on the full residual of this interval.
    # This is covered by the trees whose nontrivial left sides exceed p.
    front={}
    for p in range(1,17):
        front[p]={}
        for mode in ('free_long','separate_H_D'):
            best=optimize(889,tab,mode!='free_long',p)
            front[p][mode]=best
    assert front[16]['free_long']['forms']==1
    print('PROJECTED structural',[(p,x['separate_H_D']['T'],round(x['separate_H_D']['B'],5)) for p,x in front.items()])
    lo,hi=0,10000
    while lo+1<hi:
        mid=(lo+hi)//2
        if optimize(889,tab,True,2,mid)['room_300_T']>0:lo=mid
        else:hi=mid
    good=optimize(889,tab,True,2,lo)
    bad=optimize(889,tab,True,2,hi)
    assert good['room_300_T']>0>=bad['room_300_T']
    hurdle=dict(extra_T_per_t3_per_direction=lo,passes=good,fails=bad)
    print('PROJECTED t3 sensitivity',lo,good['T'],bad['T'],good['tree'])
    done3('retree',dict(scope='Program counts for fixed nodes, calibration against the two physical circuits, full interval DP.',trees=35357670,widths=262,
        measured_fusion=g['now_T_each'],measured_cascade=h['cohorts']['weighted']['forward_T']),
        dict(scope='All single-step left children assigned the measured gate family. Other left children granted tariff-only transfers, with or without a separate recovery stage. Supplied control bits. Projection only.',
            screens=out,forced_unit_screen_889=front,t3_sensitivity=hurdle,full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
