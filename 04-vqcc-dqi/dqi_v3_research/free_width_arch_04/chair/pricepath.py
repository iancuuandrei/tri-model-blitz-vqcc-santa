# SPDX-License-Identifier: Apache-2.0
"""Rescore each contiguous solve with a protected reciprocal.
Binary parenthesizations using unimplemented long nodes are strictly PROJECTED."""
from local4 import *
from gauge_tree import pair
from retree import immediate
from functools import lru_cache
def leaf(i):
    assert i>18
    return 42*(i+1)+(294 if i==34 else 360)
def unit(i,b):
    # T fwd and inverse. The preceding row passes a masked reciprocal.
    n=2*(b-i-1)
    assert 2<=n<=i
    price=147+42*(i+1)+(66 if i==18 else 240)+immediate(i,b)
    fw=price+(24 if i==18 else -243)-12*ag.crossings(n)
    return fw,fw+12*(i!=18)
def long(i,k,b):
    # Grant both rows and every offset in a triangular-only estimate.
    # This is the chosen family, not a lower bound on other algorithms.
    n=2*(b-k)
    rank=852+24*(k-i)+12*(min(i+1,n)-(i==18))
    old=42*pair(i,k,b)+max(0,rank-877)
    core=12+42*n*(1+(i!=18))+96*ag.crossings(n)
    return old,core
def describe(total,path,count):
    return dict(variable_T=total,B=whole3(total),remaining_300_T=budget3()-total,forms=count,
        tree=path,unpriced_nodes=sum(1 for i,k,b,_ in path if k-i>1))
def best(min_long,policy):
    @lru_cache(None)
    def solve(i,b):
        if b-i==1:return (2*leaf(i),[],1)
        options=[];count=0
        for k in range(i+1,b):
            if k==i+1:
                if 2*(b-k)>i:continue
                first=0;left=[];countl=1
                cost=sum(unit(i,b))
            else:
                if k-i<min_long:continue
                l=solve(i,k)
                if l is None:continue
                first,left,countl=l
                prior,core=long(i,k,b)
                if policy=='floor':cost=2*max(prior,core)
                elif policy=='root':cost=2*(max(prior,core) if i==18 and b==35 else prior)
                elif policy=='grant':cost=2*prior
                else:raise ValueError(policy)
            r=solve(k,b)
            if r is None:continue
            last,right,countr=r
            options.append((first+last+cost,left+[[i,k,b,cost]]+right))
            count+=countl*countr
        if not options:return None
        return (*min(options),count)
    hit=solve(18,35)
    if hit is None:return None
    price,path,count=hit
    # The last isolated leaf of each side was charged inside solve.
    return describe(price+2*3042,path,count)
def original():
    plan=read(HERE4/'astra_pivot'/'receipt.json')['PROJECTED']['carried_across_tree']
    joins={18:22,19:22,20:22,26:28,28:32,29:32,30:32}
    x=y=3042
    for r in plan['leaves']:
        i=r['i'];a,b=unit(i,joins[i]) if i in joins else (leaf(i),leaf(i))
        assert a==r['forward_T'] and b==r['return_T']
        x+=a;y+=b
    fees=[]
    for r in plan['longs']:
        i,k,b=[r[t] for t in ['i','k','b']]
        old,core=long(i,k,b)
        assert old==r['prior_each_T']+r['access_charge_increase_each_T']
        fees.append([i,k,b,old,core])
        x+=old;y+=old
    assert (x,y)==(45375,45447)
    return x,y,fees
def main():
    x,y,f=original()
    frontier={p:{str(k):best(k,p) for k in range(4,17)} for p in ['grant','root','floor']}
    print('VERIFIED',x,y,f,flush=True)
    for k,options in frontier.items():
        print('PROJECTED',k,[(a,r['variable_T']) for a,r in options.items() if r],flush=True)
    selected={k:v['4'] for k,v in frontier.items()}
    for k,row in selected.items():
        print('PROJECTED',k,row['forms'],row['variable_T'],row['B'],row['tree'])
    assert selected['grant']['variable_T']<=x+y
    detail=sum(max(0,b-a) for i,k,j,a,b in f)
    done4('pricepath',dict(verified_sums=[x,y],longs=f,restricted_forms=selected['grant']['forms'],
        scope='Numerical ledger checks and tree enumeration. Normal paths only. Unit children use n<=i.'),
      dict(granted=x+y,grant_B=whole3(x+y),with_cores=x+y+2*detail,with_cores_B=whole3(x+y+2*detail),
           frontier=frontier,selection=selected,
           caveat='Threshold max(grant,core) is a sensitivity for this algorithm only. No credit for the missing operations.',
           build=False,net_saving=None))
if __name__=='__main__':main()
