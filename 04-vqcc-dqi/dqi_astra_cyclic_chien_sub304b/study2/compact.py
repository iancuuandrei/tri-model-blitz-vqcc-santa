# SPDX-License-Identifier: Apache-2.0
"""Compact the exact mode-selector comparisons in the freshly generated stream.

No imported netlists. Verify every opcode, control, target and word boundary
before emitting the replacement. No on-disk mutation of the compiler output.
"""
from pathlib import Path
import numpy as np
import struct,json,hashlib
import post as p
from mode_scan import network
ROOT=Path(__file__).resolve().parent
def self_check():
    # Complete local truth table for the running lexicographic decision
    # and both branch values of the final controlled exchange.
    for a in range(2):
        for b in range(2):
            for g in range(2):
                v=b^a
                t=g^a
                if v:t=0
                t^=a
                assert t==(a if a!=b else g)
                for swap in range(2):
                    u=a^(swap&v)
                    y=v^u
                    assert (u,y)==((b,a) if swap else (a,b))
def compact():
    self_check()
    metadata=json.loads((ROOT/'stack/lowering.json').read_text())
    src=ROOT/metadata['selected']
    assert src.resolve().is_relative_to(ROOT/'stack/local')
    assert metadata['sha256']==p.digest(src)
    src_report=json.loads(src.with_suffix('.resources.json').read_text())
    k=p.K.read(str(src))
    stage=next(s for s in src_report['stages'] if s['stage']=='mask_projection')
    n=len(list(network(4026)))
    old=bytes([64])+bytes([194,194,192,194,194])*12+bytes([129])+bytes([194])*36+bytes([1])
    new=bytes([64])+bytes([194,194,192,194])*12+bytes([129])+bytes([194])*12+bytes([1])+bytes([194])*12
    pos=stage['start']+k.op_types[stage['start']:stage['stop']].tobytes().index(old)
    end=pos+n*len(old)
    assert end<=stage['stop'] and k.op_types[pos:end].tobytes()==old*n
    shift=n*(len(old)-len(new))
    bi=int(np.count_nonzero(k.op_types[:pos]&64))
    ci=int(np.count_nonzero(k.op_types[:pos]&128))
    oldb=k.stream('b0')[bi:bi+n*97].reshape(n,97)
    oldc=k.stream('bc')[ci:ci+n*97].reshape(n,97)
    gt=oldb[0,0]
    assert np.all(oldb[:,0]==gt) and np.all(oldc[:,60]==gt)
    net=np.asarray(list(network(4026)),dtype=np.uint32)
    base=int(oldc[0,0])-12*int(net[0,0])
    assert base>=0 and gt>=base+4026*12 and gt<k.num_bits
    assert np.all(net[:,0]<net[:,1]) and int(net.max())<4026
    U=base+12*net[:,0:1]+np.arange(12,dtype=np.uint32)
    V=base+12*net[:,1:2]+np.arange(12,dtype=np.uint32)
    for j in range(5):
        assert np.all(oldb[:,1+j:61:5]==(V if j in (0,4) else gt))
        assert np.all(oldc[:,j:60:5]==(V if j==2 else U))
    for j in range(3):
        assert np.all(oldb[:,61+j:97:3]==(U if j==1 else V))
        assert np.all(oldc[:,61+j:97:3]==(V if j==1 else U))
    # Preserve the XOR difference until the exchange. If gt is set,
    # u ^= v now maps a to b. In either case v ^= u recovers the other bit.
    newb=np.empty((n,73),dtype='<u4')
    newc=np.empty((n,73),dtype='<u4')
    newb[:,0]=gt;newc[:,48]=gt
    for j in range(4):
        newb[:,1+j:49:4]=oldb[:,1+j:61:5]
        newc[:,j:48:4]=oldc[:,j:60:5]
    newb[:,49:61]=U;newc[:,49:61]=V
    newb[:,61:73]=V;newc[:,61:73]=U
    replacements=[('op_types','ops',pos,end,new*n),('b0','b',bi,bi+n*97,newb.tobytes()),('bc','c',ci,ci+n*97,newc.tobytes())]
    hdr=bytearray(k.raw[:104])
    for key,index in [('ops',0),('b',4),('c',5)]:
        struct.pack_into('<Q',hdr,32+8*index,k.counts[key]-shift)
    dst=ROOT/'dqi.kmb'
    with dst.open('xb') as f:
        f.write(hdr)
        last=104
        for name,key,start,stop,body in replacements:
            off,count,dt=k.offsets[name]
            size=np.dtype(dt).itemsize
            assert len(body)==(stop-start-shift)*size
            f.write(memoryview(k.raw)[last:off-8])
            f.write(struct.pack('<Q',(count-shift)*size))
            f.write(memoryview(k.raw)[off:off+start*size])
            f.write(body)
            last=off+stop*size
        f.write(memoryview(k.raw)[last:])
    after=p.K.read(str(dst))
    assert k.num_qubits==after.num_qubits and k.num_bits==after.num_bits
    assert k.registers==after.registers and k.info_tags()==after.info_tags()
    for name in ('qqq0','qqq1','qqq2','qq0','qq1','q0'):
        assert np.array_equal(k.stream(name),after.stream(name))
    for name,key,start,stop,body in replacements:
        before=k.op_types if name=='op_types' else k.stream(name)
        final=after.op_types if name=='op_types' else after.stream(name)
        assert np.array_equal(before[:start],final[:start])
        assert np.array_equal(before[stop:],final[stop-shift:])
        assert final[start:stop-shift].tobytes()==body
    del after
    ledger=p.ledger(dst,ROOT/'stack')
    assert all(a['static_T']==b['static_T'] and a['conditional_T']==b['conditional_T']
               for a,b in zip(src_report['stages'],ledger,strict=True))
    data=dict(input=metadata['sha256'],output=p.digest(dst),comparators=n,operations_saved=shift,
              bit_controls_checked=n*97,bit_targets_checked=n*97,quantum_streams_identical=True)
    (ROOT/'receipts/compact.json').write_text(json.dumps(data,indent=2))
    print(data)
if __name__=="__main__":compact()
