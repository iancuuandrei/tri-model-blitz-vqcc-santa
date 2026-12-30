# SPDX-License-Identifier: Apache-2.0
from remaining import *
from parities import parity,profile
def main():
    cc=collections.defaultdict(list)
    for name,typ,x,t in remaining():
        p=peel(t);dims=tuple(sorted(el(q)[0]for q in zip(*p)))
        cc[(typ,len(p),dims,stats(p))].append((name,typ,x,t))
    print(len(cc),'different profiles')
    for key,vv in sorted(cc.items(),key=lambda z:-len(z[1]))[:14]:
        name,typ,x,t=vv[0]
        p=peel(t)
        facts=[]
        for z in range(3):
            s=profile(p,z); f=parity(s,len(p))
            facts.append((len(f),min((a[1] for a in f),default=None),min((a[3]for a in f),default=None)))
        print(len(vv),x['i'],key[:3],[a[1]for a in key[3]],facts)
if __name__=='__main__':main()
