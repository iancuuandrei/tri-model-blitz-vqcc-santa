from finite import *
def gen():
 for m in (9,8):
  for bins in (1,0):
   yield Spec(m=m,dd=1,mode=6,bins=bins,g1=7,r1=1,ho=12 if m==9 else 32,B=7 if m==9 else 9,bias=-2 if m==9 else -4,tail=1 if m==9 else 4,route=3)
   for g,r in ((5,3),(6,1)):
    yield Spec(m=m,dd=0,mode=7,bins=bins,g1=g,r1=r,f=15,ho=0,tail=0,route=1)
 for m in (8,9):
  for dd in (0,1):
   for j in (m-2,m-1,m):
    yield Spec(m=m,dd=dd,mode=2,depth=j)
if __name__=='__main__':detailed(Test(),gen(),'breaks')
