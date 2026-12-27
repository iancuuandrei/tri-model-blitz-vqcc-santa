# SPDX-License-Identifier: Apache-2.0
"""Full-domain bit-sliced KMX replay, independent of the native subset tests."""
from gates import *
from collections import Counter
import subprocess
def encode():
    ops=bytearray()
    turns=[]
    digest=hashlib.sha256()
    fr=kmx()
    header=next(fr)
    assert header==''.join(f'APPEND_TO_REGISTER q{i} r0\n' for i in range(22))+'REGISTER r0 "x"\n'
    digest.update(header.encode('ascii'))
    hist=Counter()
    for chunk in fr:
        digest.update(chunk.encode('ascii'))
        for line in chunk.splitlines():
            op,*args=line.split()
            idx=('X','CX','CCX','CSWAP','Z_POW').index(op)
            if idx==4:
                v=Fraction(args.pop())*(1<<63)
                assert v.denominator==1
                turns.append(int(v)&MASK)
            bits=[int(q[1:]) for q in args]
            assert all(q.startswith('q') for q in args) and len(set(bits))==len(bits)==(1,2,3,3,1)[idx]
            assert min(bits)>=0 and max(bits)<35
            hist[op]+=1
            ops.extend([idx]+bits+[0]*(3-len(bits)))
    return digest.hexdigest(),hist,ops,np.array(turns,U)
def replay():
    so=ROOT/('replay.dll' if os.name=='nt' else 'replay.so')
    cmd=['g++','-std=c++17','-O3','-march=native','-shared','-fPIC','replay.cpp','-o',str(so)]
    subprocess.run(cmd,check=True)
    lib=ctypes.CDLL(str(so))
    f=lib.run
    c,p=ctypes.c_int,ctypes.c_void_p
    f.argtypes=[c,c,p,c,p,c,p]
    f.restype=c
    h,hist,op,angles=encode()
    ptr=(ctypes.c_ubyte*len(op)).from_buffer(op)
    print('encoded',h,hist,len(angles),peak(),round(time.perf_counter()-start,1),flush=True)
    native=json.loads(pathlib.Path('native.json').read_text())
    assert native['kmx_sha256']==h and native['mean_toffoli']==hist['CCX']+hist['CSWAP']
    data={}
    dh=hashlib.sha256()
    for ix,xs in enumerate(chunks(131072)):
        theta=np.empty(len(xs),U)
        code=f(int(xs[0]),len(xs),ptr,len(op)//4,angles.ctypes.data,len(angles),theta.ctypes.data)
        assert not code,(ix,code)
        dh.update(theta.astype('<u8').tobytes())
        check(data,xs,theta,reference(xs))
        theory,wraps=arithmetic(xs,WIN)
        assert not wraps and np.array_equal(theta,theory),(ix,np.flatnonzero(theory!=theta)[:5])
        if ix%4==0:print(data,round(time.perf_counter()-start,2),peak(),flush=True)
    assert data['count']==N and data['fails']==0 and data['margin_units']==native['checks']['margin_units']
    data.update(kmx_sha256=h,operation_counts=hist,phase_sha256_le_u64=dh.hexdigest(),wraps=0,
                different_from_word=0,dirty=0,x_errors=0,method='full independent packed KMX replay, all rows',
                compile=cmd[:-1],verifier_reference='r=isqrt(2^130//x), target=((r+1)>>1) mod 2^64, tol=r>>25')
    print(data)
    save('replay',data,['common.py','digits.py','bound.py','gates.py','native.json','replay.py','replay.cpp'])
if __name__=='__main__':replay()
