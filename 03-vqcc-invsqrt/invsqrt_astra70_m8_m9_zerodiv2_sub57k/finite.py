from sweep import *
def sets():
 for m in (9,8):
  for mode,dd in [(4,0),(5,1),(4,1)]:
   for keep in (2,1):
    for bias in (0,-2,-4):
     yield Spec(m=m,dd=dd,mode=mode,f=15,g1=6 if mode==5 else 5,g2=1,r1=0 if mode==5 else 3,r2=6,ho=10+keep,B=24-2*m+dd,bias=bias,tail=1,route=3)
def detailed(test,series,name):
 with open(name+'.jsonl','w') as stream:
  for i,spec in enumerate(series):
   a=test.run(spec)
   a['lp']=[test.lp(r) for r in (33,32)]
   print(i,'CD'[spec.dd],spec.m,spec.mode,spec.ho,spec.bias,spec.g1,test.s.tolist(),[(round(e['upper']),e['margin'],e['unfitted_bad'],e['steps']) for e in a['lp']],check(),flush=True)
   stream.write(json.dumps(a)+'\n');stream.flush()
if __name__=='__main__':detailed(Test(),sets(),'finite')
