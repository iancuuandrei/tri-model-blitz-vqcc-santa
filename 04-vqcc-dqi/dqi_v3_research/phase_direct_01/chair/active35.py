# SPDX-License-Identifier: Apache-2.0
"""Full high port with low projections independently computed from D,N.
The native helper is only a word oracle. No gate count for that helper."""
from middle35 import *
import subprocess,ctypes
SOURCE=HERE35/'chair/tail35.cpp'
def build():
    # Keep compiler intermediates inside the round as well.
    import os
    target=HERE35/'tmp'
    os.environ['TMP']=os.environ['TEMP']=os.environ['TMPDIR']=str(target)
    dll=target/('tail35_'+digest(SOURCE)[:16]+'.dll')
    args=['g++','-std=c++17','-O3','-Wall','-Wextra','-Werror','-shared','-static-libgcc',
          '-static-libstdc++','-Wl,--no-insert-timestamp',str(SOURCE),'-o',str(dll)]
    subprocess.run(args,cwd=target,check=True)
    ref=ctypes.CDLL(str(dll))
    func=ref.tail35
    func.argtypes=[ctypes.c_uint]+[ctypes.c_void_p]*6;func.restype=ctypes.c_int
    return func
def compute(fn,src,mask):
    v=zeros(len(src),32)
    ptr=[src,mask,F.LOG,F.EXP,F.INV,v]
    assert all(x.dtype==np.uint16 and x.flags.c_contiguous for x in ptr)
    assert src.shape==(len(v),71) and mask.shape==(L,) and len(F.LOG)==len(F.INV)==4096 and len(F.EXP)==16384
    assert F.LOG[0]==8191 and not F.EXP[8191:].any()
    assert fn(len(src),*(x.ctypes.data for x in ptr))==0
    return v
def projected(a,T,t):
    b=T[:,::1<<(t-7)].T
    f=frob(a[:,:36].T[::-1],t)
    y=zeros(len(b),len(a))
    for k in range(len(b)):y[:len(b)-k]^=mul(f[k],b[k:])
    return y
def active(fast):
    fn=build()
    mask,lam,probe,wu=masks()
    p,r=opened(mask)
    weights=eval_poly(r,np.arange(4096,dtype=F.Z))
    # Every shortened public weight, precomputed once for the sparse reference.
    subs=zeros(32,4096);x=np.arange(4096,dtype=F.Z)
    subs[0]=weights
    for j in range(1,32):subs[j]=eval_poly(r[128*j:],x)
    data=[];mom=[];checks=Counter();digest1=hashlib.sha256()
    trace=np.array([P.gf_trace12(i) for i in range(4096)],dtype=np.uint8)
    for pos,k,X,E,S in arrays(fast):
        reasons,d,n,_,_=P.run_76_batch(S.T.astype(np.int32))
        assert not any(reasons)
        y=np.ascontiguousarray(np.vstack([d,n]).T,dtype=F.Z)
        T=compute(fn,y,r)
        wt=mul(E,wu[X])
        for i in range(32):
            oracle=np.bitwise_xor.reduce(mul(wt,subs[i][X]),axis=0)
            eq(T[:,i],oracle)
        left=np.bitwise_xor.reduce(mul(p[:,None],S.T),axis=0)
        want=np.bitwise_xor.reduce(mul(probe[X],E),axis=0)
        eq(want,T[:,0]^left)
        digest1.update(canon(want))
        checks['phase_ones']+=int(trace[want].sum())
        checks['weighted']+=len(T);checks['root_count']+=X.size
        checks['all_tail_matches']+=T.size
        for t in (7,8,9,10):
            # On the first lane of each group check the alternative
            # polynomial-product formula without the reciprocal recurrence.
            a=projected(y[:1],T[:1],t)
            eq(a,active_pair(d[:,:1].astype(F.Z),n[:,:1].astype(F.Z),r,t))
            checks['alternative_columns']+=len(a)
        data.append(y);mom.append(T)
        if pos%16==0:print('VERIFIED',pos,k,checks['weighted'],flush=True)
    src=np.vstack(data);tt=np.vstack(mom)
    del data,mom
    if not fast:assert digest1.hexdigest()==read(HERE35/'receipts/domain.json')['VERIFIED']['dot_sha']
    # The physical gate simulation sees only the 71 registers in the
    # prescribed input layout. Supply N words beyond the projection unchanged.
    gate=[];ref=read(HERE35/'receipts/grouped.json')['VERIFIED']['weighted_ports']
    for power in (10,9,8,7):
        a=projected(src,tt,power)
        port=src.copy()
        port[:,36:36+len(a)]=a.T
        v=highgate(port,power,tt[:,0],plan=Grouped())
        assert v['gate_T']==next(x for x in ref if x['power']==power)['gate_T']
        gate.append(v)
        del port,a
    assert len({x['dot_sha'] for x in gate})==1
    return dict(word_oracle=checks,all_shifts_sha=sha(tt),full_field_sha=digest1.hexdigest(),
             source_sha=sha(src),word_program_sha=digest(SOURCE),ports=gate)
if __name__=='__main__':
    data=active('--fast' in sys.argv)
    print('VERIFIED',data['word_oracle'])
    result('active',data,dict(scope='Physical high phase checked with the actual Z. D,N to Z computed by classical CPU word fixtures; NOT a reversible low circuit. See grouped.json for the independent arbitrary-payload and negative controls.'))
