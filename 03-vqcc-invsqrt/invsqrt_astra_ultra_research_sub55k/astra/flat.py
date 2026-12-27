from bkm import *
def main():
    variants=[(26,27,14,c,0) for c in (0,1,2)]+[(26,27,13,c,0) for c in (0,2,3,4,5,6,7)]+[(27,27,13,c,0) for c in (6,7,8,9,10,11,12)]+[(26,27,12,c,0) for c in (12,17,20)]
    so=ROOT/('flat.dll' if os.name=='nt' else 'flat.so')
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','flat.cpp','-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    f=lib.replay_affine
    f.restype=ctypes.c_int64
    f.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*3+[ctypes.c_int]*3
    jobs=[(v,schedule(v[0],v[1],(7,22),1),dict(wraps=0)) for v in variants]
    for x in chunks(262144):
        ref=reference(x)
        for v,(js,cuts),d in jobs:
            p,end,begin,bias,e=v
            out=np.empty(len(x),U)
            d['wraps']+=f(p,len(js),int(x[0]),len(x),js.ctypes.data,cuts.ctypes.data,out.ctypes.data,begin,bias,e)
            check(d,x,out,ref)
    for v,z,d in jobs:print(v,d['fails'],d['wraps'],d['margin_units'],round(d['max_ratio'],4))
    save('flat',dict(variants={str(v):d for v,z,d in jobs}),['common.py','bkm.py','flat.py','flat.cpp'])
if __name__=='__main__':main()
