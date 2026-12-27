from finite import *
def gen():
 for tail in (1,4,2):
  for bias in (-4,-3,-5,-6):
   yield Spec(m=8,dd=1,mode=6,g1=7,r1=1,ho=32,B=9,bias=bias,tail=tail,route=3)
 for m in (8,9):
  for g in (1,2):
   for r2 in (0,1,4):
    for k in (1,2):
     yield Spec(m=m,dd=0,mode=4,g1=5,r1=3,g2=g,r2=r2,f=15,ho=10+k,B=24-2*m,bias=-1 if k==1 else 0,tail=4,route=3)
if __name__=='__main__':detailed(Test(),gen(),'lastfit')
