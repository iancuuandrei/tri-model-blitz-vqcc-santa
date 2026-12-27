from finite import *
def series2():
 for m in (9,8):
  for dd in (0,1):
   for g1,g2,r1,r2 in ((5,1,1,0),(6,2,1,0),(6,2,1,1),(5,2,3 if not dd else 1,1),(6,1,3 if not dd else 1,0),(5,1,1,1)):
    yield Spec(m=m,dd=dd,mode=4,f=15,g1=g1,g2=g2,r1=r1,r2=r2,ho=12,B=24-2*m+dd,bias=0,tail=1,route=3)
  for g in (4,5,6):
   for dep in (0,16,17):
    yield Spec(m=m,dd=1,mode=5,depth=dep,g1=g,r1=0,ho=12,B=24-2*m+1,bias=-2,tail=1,route=3)
if __name__=='__main__':detailed(Test(),series2(),'refine')
