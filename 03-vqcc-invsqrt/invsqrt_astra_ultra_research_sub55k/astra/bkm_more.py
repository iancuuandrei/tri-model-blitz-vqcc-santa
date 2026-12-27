"""Numerically exhaustive lower-precision sign-digit schedules."""
from bkm import *
def main():
    variants=[(26,end,(7,22),1,0) for end in (26,27)]+[
        (26,26,(7,21),1,0),(26,26,(7,20),1,0),(26,26,(6,19),1,0),
        (26,26,(5,16),1,0),(26,26,(4,13),1,0),(26,26,(4,8,16),0,0),
        (26,26,(7,22),1,0,29),(26,26,(7,22),1,0,31),
        (25,26,(7,22),1,0),(25,26,(5,16),1,0),(25,26,(4,13),1,0)]
    f=compile_func()
    jobs=[(v,case(*v),{}) for v in variants]
    for x in chunks(262144):
        ref=reference(x)
        for v,z,d in jobs:
            out,h,res=run(f,z,x)
            check(d,x,out,ref)
    for v,z,d in jobs:
        finish(z,d)
        print(v,d['fails'],d['margin_units'],round(d['max_ratio'],4),d['peak_packed_Q'])
    save('bkm_more',dict(variants={str(v):d for v,z,d in jobs}),['common.py','bkm_more.py','bkm.py','bkm.cpp'])
if __name__=='__main__':main()
