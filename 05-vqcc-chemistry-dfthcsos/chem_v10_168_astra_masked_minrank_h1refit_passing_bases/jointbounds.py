# SPDX-License-Identifier: Apache-2.0
from islands import *
def prove(X,rigid,L):
 # Each care-only cycle eliminates additive terms u_h and v_l. Every
 # completed mixed output span must contain its vector of cycle parities.
 A=len(X);H=(A+L-1)//L
 piv={};rank={};cycles=0
 lab=np.packbits(X,axis=1,bitorder='little').copy().view('<u4').ravel()
 for i in np.flatnonzero(rigid):
  i=int(i)
  p=(1<<(i//L))|(1<<(H+i%L));v=int(lab[i])
  while p:
   k=p.bit_length()-1
   if k not in piv:
    piv[k]=(p,v);break
   a,b=piv[k];p^=a;v^=b
  if p:continue
  cycles+=1
  while v:
   k=v.bit_length()-1
   if k not in rank:rank[k]=v;break
   v^=rank[k]
 return dict(rank=len(rank),cycles=cycles,rigid=int(rigid.sum()),basis=list(rank.values()))
if __name__=='__main__':
 allr=[]
 for n in names:
  f=load(n);q=f['angle_words'];cost=np.load(n+'.cost.npy')
  dead=comp.compute_givens_deadmask(q,f['tree_edges'])
  for b in range(15):
   x=bits(np.bitwise_xor(*pair(q,b)))
   cb=cost[:,5*b:5*b+5].reshape(-1,30)
   for L in (16,8):
    for pct in ([0,15,20,25,30,35,38] if b>=6 else [0]):
     if pct==0:
      rigid=~dead[:,5*max(0,b-1):5*(b+1)].any(axis=1)
     else:rigid=cb.min(1)>np.quantile(cb[76:],pct/100)
     if pct>0 and b>6:
      prior=cost[:,5*b-5:5*b].reshape(-1,30)
      rigid &= prior.min(1)>np.quantile(prior[76:],pct/100)
     rec=prove(x,rigid,L)
     allr.append(dict(base=n,b=b,L=L,pct=pct,**rec))
  print(n,[(p,sum(s['rank']==30 for s in allr if s['base']==n and s['pct']==p)) for p in (0,15,20,25,30,35,38)],flush=True)
 dump('jointbounds.json',allr)


