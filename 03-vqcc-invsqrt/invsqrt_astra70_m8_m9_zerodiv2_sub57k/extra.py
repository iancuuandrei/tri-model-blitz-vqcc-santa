from finite import *
def gen():
 for g in (7,8):
  for mode in (5,6):
   for ho,bias in ((32,-4),(42,-4),(12,-4),(52,-6),(1,0),(7,-1)):
    yield Spec(m=8,dd=1,mode=mode,f=15,g1=g,r1=1 if mode==6 else 0,g2=2,r2=0,ho=ho,B=9,bias=bias,tail=1,route=3)
 for m in (8,9):
  for r2 in (0,1):
   for tail in (1,2,4):
    yield Spec(m=m,dd=0,mode=4,g1=5,r1=3,g2=2,r2=r2,f=15,ho=12,B=24-2*m,bias=0,tail=tail,route=3)
 for m in (8,9):
  for dd in (0,1):
   for bins in (0,1):
    for mode in (4,5) if dd else (4,):
     yield Spec(m=m,dd=dd,mode=mode,bins=bins,g1=7,r1=0 if mode==5 else 1,g2=3,r2=0,f=15,ho=1,B=24-2*m+dd,bias=0,tail=1,route=3)
if __name__=='__main__':detailed(Test(),gen(),'extra')
