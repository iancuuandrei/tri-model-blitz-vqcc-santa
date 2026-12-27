from finite import *
def gen():
 for g in (6,7,5):
  for rule in (0,1,2,3,4,5,6):
   yield Spec(m=9,dd=1,mode=6,g1=g,r1=rule,ho=12,B=7,bias=-2,tail=1,route=3)
 for m in (9,8):
  for g in (6,):
   for r in (1,0):
    for k in (1,2):
     yield Spec(m=m,dd=0,mode=4,g1=g,r1=1,g2=2,r2=r,f=15,ho=10+k,B=24-2*m,bias=-1 if k==1 else 0,tail=1,route=3)
if __name__=='__main__':detailed(Test(),gen(),'streamed')
