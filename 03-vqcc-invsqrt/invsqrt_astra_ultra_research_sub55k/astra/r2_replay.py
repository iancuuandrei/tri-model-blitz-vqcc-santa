"""Replay all actual mixed-decoder cut states. Native sample and full KMX bit slices."""
from r2_decoder import *
import subprocess
from collections import Counter
def encode():
    km=kickmix()
    demo=np.unique(np.r_[np.arange(1,201),1043490,N,
              np.random.default_rng(202612271).integers(1,N+1,1600)]).astype(I)
    k,n,P,h,u=trace(demo)
    g,A=coeff(P,r=28)
    expected=phase(k,g,A,u,28)
    codes=cut_input(k,h,u)
    inp=((codes[None,:]>>np.arange(35,dtype=U)[:,None])&1)!=0
    q=km.array([km.q(i) for i in range(35)])
    sim=km.Simulator(batch_size=len(demo),seed=801,counting_operations=True,debug_print=False)
    sim.clear_for_shot();sim.write_across_shots(q,inp)
    buf=bytearray();ang=[];hist=Counter()
    stage={};sha=hashlib.sha256();first=HEADER
    for name,ops in pipeline():
        if not ops:continue
        txt=first+text(ops);first=''
        sha.update(txt.encode('ascii'))
        c=km.Circuit(txt)
        assert c.num_qubits<=35
        sim.do(c)
        s=c.operation_statistics()
        entry=stage.setdefault(name,dict(products=0,rotations=0,ops=0,t=0))
        entry['products']+=int(s.num_toffoli_like)
        entry['rotations']+=int(s.num_z_pow(min_clifford_hierarchy_level=4))
        entry['t']+=int(s.num_t_like)
        entry['ops']+=len(c)
        pair=None
        for line in ops:
            op,*args=line.split()
            hist[op]+=1
            if pair is not None:
                assert op=='CZ' and args[2:]==['if',pair[1]]
                bits=[int(args[0][1:]),int(args[1][1:]),int(pair[0][1:])]
                assert len(set(bits))==3
                buf.extend([5]+bits)
                pair=None;continue
            if op=='HMR':
                assert name=='mixed wrap'
                pair=args
                continue
            kind=('X','CX','CCX','CSWAP','Z_POW').index(op)
            if kind==4:
                val=Fraction(args.pop())*(1<<63)
                assert val.denominator==1
                ang.append(int(val)&MASK)
            bits=[int(b[1:]) for b in args]
            assert min(bits)>=0 and max(bits)<35 and len(bits)==len(set(bits))
            buf.extend([kind]+bits+[0]*(3-len(bits)))
        assert pair is None
        if peak()>=460000000:raise MemoryError
    assert np.array_equal(sim.read_across_shots(q),inp)
    def val(i):
        num,den=sim.read_shot_phase(i).as_integer_ratio()
        return ((((num<<64)//den)+1)>>1)&MASK
    z=np.fromiter(map(val,range(len(demo))),U,len(demo))
    assert np.array_equal(z,expected)
    s=sim.operation_statistics()
    assert s.num_toffoli_like==sum(v['products'] for v in stage.values())*len(demo)
    assert s.num_z_pow(min_clifford_hierarchy_level=4)==sum(v['rotations'] for v in stage.values())*len(demo)
    return dict(native_count=len(demo),native_module=digest(km.__file__),hash=sha.hexdigest(),
                stages=stage,histogram=hist,products=int(s.num_toffoli_like//len(demo)),
                rotations=int(s.num_z_pow(min_clifford_hierarchy_level=4)//len(demo)),direct_t=int(s.num_t_like//len(demo))),buf,np.array(ang,U)
def main():
    so=ROOT/('r2_replay.dll' if os.name=='nt' else 'r2_replay.so')
    cmd=['g++','-std=c++17','-O3','-march=native','-shared','-fPIC','r2_replay.cpp','-o',str(so)]
    subprocess.run(cmd,check=True)
    lib=ctypes.CDLL(str(so));f=lib.run;c,p=ctypes.c_int,ctypes.c_void_p
    f.argtypes=[p,c,p,c,p,c,p];f.restype=c
    result,ops,angles=encode()
    ptr=(ctypes.c_ubyte*len(ops)).from_buffer(ops)
    print(result,round(time.perf_counter()-start,1),peak(),flush=True)
    acc=hashlib.sha256();data={}
    for i,xs in enumerate(chunks(65536)):
        k,n,P,h,u=trace(xs)
        raw=cut_input(k,h,u)
        theta=np.empty(len(xs),U)
        code=f(raw.ctypes.data,len(xs),ptr,len(ops)//4,angles.ctypes.data,len(angles),theta.ctypes.data)
        assert code==0,(i,code)
        check(data,xs,theta,reference(xs))
        g,A=coeff(P,r=28)
        assert np.array_equal(theta,phase(k,g,A,u,28))
        acc.update(theta.astype('<u8').tobytes())
        if i%10==0:print(data,round(time.perf_counter()-start,1),peak(),flush=True)
    assert not data['fails'] and data['count']==N
    assert acc.hexdigest()==json.load(open('r2_decoder.json'))['phase_hash']
    result.update(packed=data,phase_hash=acc.hexdigest(),restored=True,checked_hmr_cz_pairs=result['histogram']['HMR'],
           Q=35,method='full actual V,H,k cut to phase and back. X-register front end through j14 excluded',
           price=score(35,result['products'],result['rotations'],result['direct_t'],data['margin_units']))
    print(result,flush=True)
    save('r2_replay',result,['common.py','bkm.py','gates.py','r2_gain.py','r2_mixed_math.py','r2_mixed_math.json','r2_decoder.py','r2_decoder.json','r2_replay.py','r2_replay.cpp'])
if __name__=='__main__':main()
