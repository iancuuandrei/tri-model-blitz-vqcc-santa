"""KMB serialization and independent native replay with injected faults."""
from fast81 import *
import struct
replay=ct.CDLL(str(HERE/'replay81.dll')).replay
replay.argtypes=[ct.c_int]*6+[ct.c_void_p]*4;replay.restype=ct.c_int
def inspect_raw(raw,prev,post,rec):
    assert prev.shape==post.shape and prev.ndim==2
    j=prev.shape[1];hdr=struct.unpack_from('<4I9Q',raw,16)
    v,nq,nb,nreg,nop,*sz=hdr
    assert raw[:16]==kmb77.MAGIC and v==2 and nreg==j+1
    assert rec['A']==len(prev) and rec['J']==j and rec['nq']==nq<=128
    assert rec['hmr']==nb and rec['ops']==nop and rec['ccx']==sz[0] and sz[-3:]==[0]*3
    k=104
    for name,lst in kmb77.make_registers(11,7,j).items():
        kind,size=struct.unpack_from('<QQ',raw,k);k+=16
        assert kind==0 and struct.unpack_from('<II',raw,k)==(len(name),len(lst))
        assert raw[k+8:k+8+len(name)]==name.encode()
        assert tuple(x|0x80000000 for x in lst)==struct.unpack_from('<'+'I'*len(lst),raw,k+8+len(name))
        k+=size
    pos=k
    for i,expected in enumerate([nop,4*sz[0],4*sz[0],4*sz[0],4*sz[1],4*sz[1],4*sz[2],4*sz[3],4*sz[4],0,8],1):
        assert struct.unpack_from('<QQ',raw,pos)==(i,expected)
        pos+=16+expected
    assert pos==len(raw)
    a=np.ascontiguousarray(prev,'u1');b=np.ascontiguousarray(post,'u1')
    muts=(ct.c_int*12)()
    ret=replay(len(prev),j,nq,nb,nop,sz[0],raw[k:],a.ctypes.data,b.ctypes.data,muts)
    assert ret==0 and all(muts),(rec,ret,list(muts))
    return dict(checked=2*len(prev),mutation_count=len(muts),killed=sum(bool(t) for t in muts),sha256=hashlib.sha256(raw).hexdigest(),
        phase_coeffs=2*len(prev)*nb,mutations=''.join(map(str,muts)))
def certify_trace(rec,ops,p,q,path=None,independent=False):
    raw=kmb77.encode_kmb(ops,11,7,p.shape[1])
    rec.update(inspect_raw(raw,p,q,rec))
    if independent:
        nq,nb,decoded=kmb77.decode_kmb(raw,11,7,p.shape[1])
        assert ops==decoded and verify(decoded,p,q)
    rec['trace']=''
    if path:
        f=Path(path);f.parent.mkdir(exist_ok=True,parents=True)
        f.write_bytes(raw)
        rec['trace']=f.as_posix()
    return rec
if __name__=='__main__':
    q,g,w=table(1473,6,340)
    for k in (0,10,12):
        p=q[:,k-1] if k else np.zeros_like(q[:,0])
        for mode in ('38','47','56'):
            t=time.perf_counter();rec,ops=build(p,q[:,k],g,mode)
            certify_trace(rec,ops,p,q[:,k],independent=True)
            print(k,mode,rec['ccx'],rec['mutations'],time.perf_counter()-t,rss(),flush=True)
    check()

