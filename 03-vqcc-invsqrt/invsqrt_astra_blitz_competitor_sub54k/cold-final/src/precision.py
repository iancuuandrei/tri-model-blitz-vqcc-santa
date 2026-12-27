# SPDX-License-Identifier: Apache-2.0
"""Ablate the number of quotient digits available to the correction. Arithmetic only."""
from model import *
from opt import fit
import json,sys

def optimize(f):
    folder=ROOT.parent/'work'
    a=np.load(folder/f'front{f}.npz')
    p,q,k=a['p'],a['q'],a['k']
    z=np.load(folder/'ref.npz')
    tar,tol=z['target'],z['tol']
    seq=np.arange(-262144,262144,dtype=np.int32)
    ids=np.unique(p)+262144
    report=[]
    for cut in (0,5,6,7,4,3):
        mid=((seq>>cut)+0.5)*(1<<cut)-0.5
        t=mid/float(1<<25)
        C=(1<<27)*(t*t*(3/8+t*(5/16+t*(35/128+t*(63/256)))))
        for bias in (2.5,2.0,3.0):
            if cut:
                marker=(seq>>cut)&1
                corr=2*np.floor((C+bias-marker+1)/2).astype(np.int32)+marker
            else:
                corr=np.floor(C+bias+0.5).astype(np.int32)
            # Top binary interval cannot extend past the representable numerator.
            idx=seq.max() if not cut else int(p.max())>>cut
            if cut and ((corr[p.max()+262144]+int(p.max())*2)>=524288):
                corr[(seq>>cut)==idx]-=2
            field=2*seq+corr
            u=field[p+262144]
            nc=len(ids)-len(np.unique(field[ids]))
            y,_=main(q,u)
            if np.any((u< -524288)|(u>=524288)|(y<1<<25)|(y>=1<<26)) or nc:
                print('outside or collision',cut,bias,nc,u.min(),u.max(),flush=True)
                continue
            r=fit(y,k,tar,tol,n=32,fast=True)
            print('dense',f,cut,bias,r.get('upper'),r.get('margin'),r.get('charge'),flush=True)
            report.append(dict(f=f,cut=cut,bias=bias,collision=nc,n=len(y),result=r))
            (folder/f'precision{f}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':optimize(int(sys.argv[1]))

