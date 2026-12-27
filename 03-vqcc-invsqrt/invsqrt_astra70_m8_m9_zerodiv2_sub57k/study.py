from finite import *
def gen():
 for mode in (5,4):
  for slope in (2,3,4):
   for bias in (0,-2,-4):
    yield Spec(m=8,dd=1,mode=mode,f=15,g1=6,r1=1 if mode==4 else 0,g2=2,r2=0,ho=12+10*slope,B=9,bias=bias,tail=1,route=3)
 for m in (8,9):
  for dd in (0,1):
   for dep in (21-m,22-m,23-m,24-m):
    yield Spec(m=m,dd=dd,mode=3,depth=dep,bins=0,route=0)
   for bins in (0,1):
    for mode in ((5,4) if dd else (4,)):
     yield Spec(m=m,dd=dd,mode=mode,bins=bins,f=15,g1=6,r1=1 if mode==4 else 0,g2=2,r2=1,ho=12,B=24-2*m+dd,bias=-2 if mode==5 else 0,tail=1,route=3)
 for m in (8,9):
  for bias in (0,1):
   for g1,g2 in ((6,1),(6,2),(5,2)):
    yield Spec(m=m,mode=4,g1=g1,r1=1 if g1==6 else 3,g2=g2,r2=1,f=15,ho=11,B=24-2*m,bias=bias,tail=1,route=3)
if __name__=='__main__':detailed(Test(),gen(),'study')
