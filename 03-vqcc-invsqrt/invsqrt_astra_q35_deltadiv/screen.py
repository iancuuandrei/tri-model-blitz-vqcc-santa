# SPDX-License-Identifier: Apache-2.0
"""Exhaustive integer gate-design screen."""
from model import *
from series import series,ho
from rotation_lp import fit,charge
import json,time,sys
def evaluate(m,g1=3,g2=2,guards=(0,1,2),mode=.75,output=None):
    x=np.arange(1,NMAX+1,dtype=np.int64)
    k,n,d,a,th,r1,p,r2=front(x,m,g1=g1,g2=g2)
    print('front',m,g1,g2,p.min(),p.max(),flush=True)
    lo,hi=int(p.min()),int(p.max())
    ph=np.arange(lo,hi+1)
    target=2**36/np.sqrt(n)
    for guard in guards:
        table=ho(ph,m,guard,mode)
        vv=(1<<27)*((1-(ph*2+1)/(1<<26))**-.5-1)
        print('ho',m,guard,mode,'error range',float(min(table-vv)),float(max(table-vv)), 'collisions',len(table)-len(np.unique(table)), 'end',table[-1],flush=True)
        for offset in (0,):
            reg=table[p-lo]+offset
            reg=np.minimum(reg,(1<<(26-m))-1)
            y,rem=div((1<<27)+reg,d,m,25-m,m)
            er=(y+.5-target)*(1<<24)/target
            print('bias',offset,'ratio',abs(er).max(),'bad',int((abs(er)>1).sum()),'word_max',y.max(), 'worst_x',x[np.argmax(abs(er))],flush=True)
            if output and offset==0:np.savez(output+str(guard)+'.npz',y=y,k=k)
if __name__=='__main__':
    evaluate(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),tuple(int(q) for q in sys.argv[4]),float(sys.argv[5]),'analysis/words'+''.join(sys.argv[1:4])+'_')
