# SPDX-License-Identifier: Apache-2.0
"""What must a purported reverse slice multiplier see at END?
Track the first clean gap and the shortest high-prefix threshold that works."""
from common import *
sys.path.insert(0,str(BASE/'work/key11'))
from numeric import main
from idle import adjusted
from folded import correction
from exception import adjust_pre_div2
def run():
    lo=np.full(128,1<<30,I);hi=np.zeros(128,I);ixlo=hi.copy();ixhi=hi.copy()
    flips=0;entry=[];boundary=[]
    for x in chunks(65536):
        k,q,P,_,_=adjust_pre_div2(x);u=2*P+correction()[(P>>7)+2048];y,r=adjusted(q,u,k)
        f=q&127
        np.minimum.at(lo,f,y);np.maximum.at(hi,f,y)
        ii=np.flatnonzero(y==lo[f]);ixlo[f[ii]]=x[ii]
        ii=np.flatnonzero(y==hi[f]);ixhi[f[ii]]=x[ii]
        flips+=int(np.sum((y>>25)!=1))
    assert flips==0
    results={}
    for drop in (1,2,3):
        stride=1<<drop
        edges=[i for i in range(1,128) if i%stride]
        t=np.array(edges)
        gap=lo[t-1]-hi[t]
        tab=[]
        for shift in range(25):
            a=lo[t-1]>>shift;b=hi[t]>>shift
            hits=np.flatnonzero(a<=b)
            first=None
            if len(hits):
                j=int(t[hits[0]])
                first=[int(ixlo[j-1]),int(ixhi[j]),int(lo[j-1]),int(hi[j])]
            tab.append(dict(shift=shift,bad_intervals=len(hits),example=first))
        exact=next((i-1 for i,w in enumerate(tab) if w['bad_intervals']),24)
        results[drop]=dict(least_prefix=25-exact,discarded=exact,min_gap=int(gap.min()),trials=tab)
        print(drop,'minimum gap',int(gap.min()),'prefix',25-exact,'last available cut',tab[4],'first failed',tab[exact+1],flush=True)
    # When the upper 6 bits identify the pair of bins, v0 is exactly a
    # comparison to a table threshold. The two consecutive legal witnesses
    # at a bad cut have identical upper q and prefix y but different v0.
    write('wildeager',dict(keys='q above dropped digits and the high prefix of the 25 low output digits. Test excludes the low remainder and other side information.',
        minimum=lo.tolist(),maximum=hi.tolist(),min_witness=ixlo.tolist(),max_witness=ixhi.tolist(),cases=results,rows=N))
if __name__=='__main__':run()
