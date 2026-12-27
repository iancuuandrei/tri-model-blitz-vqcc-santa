# SPDX-License-Identifier: Apache-2.0
"""Exact pair certificates for prefix truncation and the floor of a specific compiler template."""
import math,json,csv
from fractions import Fraction as F
from pathlib import Path
eps=F(1,1<<24)
H=1<<20
N=3133452
def encode(x):
    k=(22-x.bit_length())//2
    return x<<(2*k),k
def nearest(n,C):
    return min(C,key=lambda b: F(abs(n-b),b))
def observe(C,bits,policy,kind):
    # All witnesses use k=0. Choosing the first center to the right of H also
    # tests the 4,6,8 family where error at H is close to zero.
    C=[b<<18 for b in C]
    drange=max(abs(nearest(n,C)-n) for n in range(H,4*H,1<<15))
    samples={H,4*H-4,N,2*H}
    for l,r in zip(C,C[1:]):
        v=2*l*r//(l+r)
        samples.update([v-1,v,v+1])
    drange=max(abs(nearest(n,C)-n) for n in samples)
    # This independent certificate uses the family-wide magnitude grid.
    delta_step=1<<max(0,drange.bit_length()-bits)
    n_step=1<<(22-bits)
    def ix(a,s):return (a+(s//2 if policy=='nearest' else 0))//s
    def bounds(n,b,d):
        v=b*b
        coeff={'both':F(1),'divisor':F(1,d*d),'square':F(n)}[kind]
        return tuple((F(v,n)*(1+s*eps)**2+n-2*b)*coeff for s in (-1,1))
    seen={}
    # Probe the lower edge of any bin carrying a large |delta|.
    for p in sorted(samples|{v-65536 for v in C}|{v+65536 for v in C}):
        if not H<=p<=N:continue
        for n in range(p,min(p+3000,N+1)):
            b=nearest(n,C)
            d=n-b
            if not d:continue
            key=(b,d<0,ix(abs(d),delta_step) if kind!='divisor' else None,ix(n,n_step) if kind!='square' else None)
            A,B=bounds(n,b,d)
            if key in seen:
                x,L,U=seen[key]
                if max(A,L)>min(B,U):
                    gap=max(A,L)-min(B,U)
                    return dict(x1=x,x2=n,center=b,delta_step=delta_step,n_step=n_step,key=list(key),
                                feasible_1=[str(L),str(U)],feasible_2=[str(A),str(B)],gap=str(gap))
            else:seen[key]=(n,A,B)
    raise RuntimeError((C,bits,policy,kind))
def run():
    cert={}
    for label,C in [('two',[6,12]),('four',[5,7,10,14]),('three',[4,6,8]),('dyadic',[4,8,16])]:
        for bits in (10,11,12):
            for policy in ('floor','nearest'):
                for kind in ('both','divisor','square'):
                    cert[f'{label}_{bits}_{policy}_{kind}']=observe(C,bits,policy,kind)
    # Check that witnesses survive the actual truncation grids used in intervals.cpp.
    rows=list(csv.DictReader(Path('intervals.csv').open()))
    duplicates=[]
    for row in rows:
        if row['frac']!='0' or row['bits_delta']!='22' or row['bits_n']!='22':continue
        if row['family'] not in ['0','-1','2','4']:continue
        C={'2':[6,12],'4':[5,7,10,14],'0':[4,6,8],'-1':[4,8,16]}[row['family']]
        pair=[int(row['first_pair_x1']),int(row['first_pair_x2'])]
        coords=[]
        for x in pair:
            n,k=encode(x);b=nearest(n,[z<<18 for z in C])
            z=(2*b*b+n)//(2*n)
            coords.append([k,b,z])
        assert coords[0]==coords[1]
        duplicates.append(dict(family=C,x=pair,common=coords[0],equal_adjacent=int(row['in_bin_equal_adjacent'])))
    # An explicit basis transposition moves at most two specified addresses.
    limits={}
    for file in ('root_to_d.csv','d_to_phase.csv'):
        table=[tuple(map(int,row)) for row in csv.reader(Path(file).open())]
        count=sum(a!=b for a,b in table)
        limits[file]=dict(keys=len(table),nonfixed=count,min_swaps=(count+1)//2,mcx_controls=14,
                          min_ccx_this_ladder_one_way=(count+1)//2*48)
    fit=json.loads(Path('n9_6_26_1_25_18_-1_0_0_0_33.json').read_text())
    facts=dict(prefix_certificates=cert,integer_radical_collisions=duplicates,explicit_swap_limits=limits,
               continuous_radius={m:(4**(1/m)-1)/(4**(1/m)+1) for m in [1,2,4,8]},
               score_on_Q36_if_unchanged_toffoli=36*(1322.5+fit['charge']),
               Q36_thresholds={s:int(s)/36-fit['charge'] for s in ('49000','58597')},
               isolated_ripple_floor=2*(205+266)+96.5+46+117)
    Path('bounds.json').write_text(json.dumps(facts,indent=2))
    print(len(cert),'disjoint pairs',limits,duplicates)
if __name__=='__main__':run()
