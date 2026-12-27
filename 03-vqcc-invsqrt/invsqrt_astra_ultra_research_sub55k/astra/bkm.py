"""Multiplicative sign digits, centered by exact rational tail scales."""
from common import *
from fractions import Fraction
import subprocess
def schedule(p,end,repeat,center=1):
    js=sorted(list(range(2,end+1))+list(repeat))
    assert max(js)==end
    tail=Fraction(1)
    cuts=[]
    for j in js[::-1]:
        tail*=Fraction((1<<(2*j))-1,1<<(2*j))
        cuts.append(int((1<<p)/(tail if center else 1)))
    return np.array(js,np.int32), np.array(cuts[::-1],I)
def compile_func():
    so=ROOT/('bkm.dll' if os.name=='nt' else 'bkm.so')
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','bkm.cpp','-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    f=lib.trace
    f.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*7+[ctypes.c_int]
    f.restype=None
    return f
def case(p,end,repeat,center,twice,ybits=40):
    js,cuts=schedule(p,end,repeat,center)
    return (p,ybits,len(js),js,cuts,np.full(len(js),1<<60,I),np.full(len(js),-1,I),twice)
def run(f,args,x):
    p,ybits,n,js,cuts,mins,maxs,twice=args
    out=np.empty(len(x),U);h=np.empty(len(x),np.uint32);res=np.empty(len(x),np.int32)
    f(p,ybits,n,int(x[0]),len(x),*(v.ctypes.data for v in (js,cuts,out,mins,maxs,h,res)),twice)
    return out,h,res
def finish(args,d):
    p,ybits,n,js,cuts,mins,maxs,twice=args
    widths=[(int(u)-int(l)).bit_length() for l,u in zip(mins,maxs)]
    qs=[4+i+1+w for i,w in enumerate(widths)]
    d.update(p=p,ybits=ybits,n=n,js=js.tolist(),cuts=cuts.tolist(),mins=mins.tolist(),maxs=maxs.tolist(),
        widths=widths,packed_Q=qs,peak_packed_Q=max(qs),twice=twice)
def main():
    variants=[(p,25,(7,22),1,0) for p in (25,26,27,28,29)]+[
        (27,25,(),1,0),(27,25,(7,),1,0),(27,25,(7,22),0,0),
        (27,25,(4,8,16),0,0),(27,25,(7,22),1,1),
        (27,24,(7,22),1,0),(27,26,(7,22),1,0),(28,26,(7,22),1,0),
        (27,25,(7,22),1,0,28),(27,25,(7,22),1,0,30)]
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
    save('bkm',dict(variants={str(v):d for v,z,d in jobs}),['common.py','bkm.py','bkm.cpp'])
if __name__=='__main__': main()
