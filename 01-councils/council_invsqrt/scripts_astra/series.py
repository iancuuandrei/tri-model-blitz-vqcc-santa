"""Reproduce the three retained candidates. Run from this directory, one process."""
from fit import *
def generation(choices):
    for name,kw in choices:
        r=check(kw)
        Path(name+'.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':
    generation([
      ('f13',dict(m=6,F=13,f=5,r2=1,f2=3,cut=11,mode=3,bias=2,f3=1,r3=4)),
      ('f13mix',dict(m=7,split=192,F=13,e=3,f=5,r2=1,f2=3,cut=12,mode=3,bias=2,f3=1,r3=4)),
      ('narrow7',dict(m=7,F=13,f=5,r2=1,f2=2,cut=12,mode=3,bias=2,f3=1,r3=4))])