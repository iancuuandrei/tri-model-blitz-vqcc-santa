# SPDX-License-Identifier: Apache-2.0
"""All-branch phase verification, mutation and native checks on actual KMB bytes."""
from limit120 import *
import numpy as np, kickmix as km
import kmb_codec as kc
from dfthcsos.scoreinfra import circuits as c
import json,io,hashlib,time,gc
from collections import Counter

def sha(buf):
    return hashlib.sha256(buf).hexdigest()
def digest(w):
    return sha(np.ascontiguousarray(w,dtype=np.uint8).tobytes())
def data(a):
    if isinstance(a,np.integer):return int(a)
    if isinstance(a,np.bool_):return bool(a)
    if isinstance(a,Path):return str(a)
    raise TypeError(type(a))
def dump(path,d):
    p=Path(path)
    assert p.resolve().is_relative_to(ROOT)
    p.parent.mkdir(exist_ok=True,parents=True)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,indent=2,default=data,allow_nan=False),encoding='utf-8')
    t.replace(p)
def packed(a):
    return int.from_bytes(np.packbits(a,bitorder="little"),'little')
def vec(x):
    return [packed((col>>i)&1) for col in x.T for i in range(7)]
def start(a,x,nq,nb,formal):
    w=[packed((np.arange(a)>>i)&1) for i in range(11)]+vec(x)+[0]*(nq-46)
    if formal:
        for i in range(35): w[11+i]^=1<<(a+i)
    return w,[0]*nb
def play(a,nq,nb,ops,state,formal=False):
    w,phase=state
    mask=(1<<a)-1
    for op in ops:
        tag=op[0]
        if tag=='CX': w[op[2]]^=w[op[1]]
        elif tag=='CCX':
            _,u,v,t=op
            if formal:assert (w[u]|w[v])>>a==0
            w[t]^=w[u]&w[v]
        elif tag=='X': w[op[1]]^=mask
        elif tag=='HMR':
            _,u,b=op
            assert u>=46 and not phase[b]
            phase[b]=w[u]
            w[u]=0
        elif tag=='CZ':
            _,u,v,b=op
            if formal:assert (w[u]|w[v])>>a==0
            phase[b]^=w[u]&w[v]
        elif tag=='Z':phase[op[2]]^=w[op[1]]
        elif tag=='NEG':phase[op[1]]^=mask
        else: raise ValueError(tag)
    return w,phase
def matches(state,expected):
    return state[0]==expected[0] and not any(state[1])
def symbolic(ops,nq,nb,x,y,formal=False,mut=True):
    a=len(x)
    assert [op[-1] for op in ops if op[0]=='HMR']==list(range(nb))
    b=-1
    for op in ops:
        if op[0]=='HMR':b+=1
        if op[0] in ('NEG','CZ','Z'):assert 0<=op[-1]<=b
    def run(u,v,mode):
        state=play(a,nq,nb,ops,start(a,u,nq,nb,mode),mode)
        expected=start(a,v,nq,nb,mode)
        assert matches(state,expected)
        return state,expected
    run(y,x,False)
    final,expected=run(x,y,formal)
    if not mut:return []
    bad=[]
    # Shared-prefix replay. Each suffix is a distinct physical gate appended to the circuit.
    for o in [('X',i) for i in range(11,31)]+[('X',0),('X',nq-1),('Z',0,0),('HMR',11,0),('Z_POW',0,0.5)]:
        try:
            if matches(play(a,nq,nb,[o],(final[0].copy(),final[1].copy()),formal),expected):
                raise RuntimeError('escaped suffix '+str(o))
        except (ValueError,AssertionError):pass
        bad.append(o)
    for tag in ('CCX','CZ','CX'):
        for i,op in enumerate(ops):
            if op[0]!=tag:continue
            try:
                if matches(play(a,nq,nb,ops[:i]+ops[i+1:],start(a,x,nq,nb,formal),formal),expected):continue
            except AssertionError:pass
            bad.append(('drop',i,op))
            break
    assert len(bad)>=27
    return bad
def native(raw,x,y,seed,counts_live):
    circ=km.Circuit.from_file(io.BytesIO(raw),'kmb')
    layout=c.register_layout([circ])
    c._reject_rotations([circ])
    assert layout.brot==7 and layout.batch_size==5 and len(layout.selection)==11
    A=len(x)
    cnt=int(circ.operation_statistics().num_toffoli_like)
    tot=[0,0]
    wr=km.array([q for r in layout.words for q in r])
    def bits(w):
        return ((w.T[:,None,:]>>np.arange(7)[None,:,None])&1).astype(bool).reshape(35,A)
    xx,yy=bits(x),bits(y)
    aa=((np.arange(A)[None,:]>>np.arange(11)[:,None])&1).astype(bool)
    for starti in range(0,64,12):
        n=min(12,64-starti)
        addr,p,q=[np.tile(a,(1,n)) for a in (aa,xx,yy)]
        sim=km.Simulator(batch_size=n*A,debug_print=False,counting_operations=counts_live,seed=seed+starti)
        sim.use_same_registers_as(circ)
        for di,(u,v) in enumerate(((p,q),(q,p))):
            sim.clear_for_shot()
            sim.clear_operation_statistics()
            sim.write_across_shots(layout.selection,addr)
            sim.write_across_shots(wr,u)
            sim.do(circ)
            c._check_state(sim,circ,layout,addr,'120')
            assert np.array_equal(sim.read_across_shots(wr),v)
            tot[di]+=int(sim.operation_statistics().num_toffoli_like) if counts_live else n*A*cnt
        del sim
    assert tot==[64*A*cnt]*2
    return tot,cnt,int(circ.num_qubits)
def audit(raw,x,y,mode='strict',seed=120):
    t=time.monotonic()
    nq,nb,ops=kc.decode_kmb(raw)
    assert nq<=128 and kc.encode_kmb(ops)==raw
    m=symbolic(ops,nq,nb,x,y,mode=='strict')
    rng=np.random.default_rng(seed)
    z=rng.integers(0,128,x.shape,dtype='u1')
    s=play(len(x),nq,nb,ops,start(len(x),z,nq,nb,False))
    wrong=sum((p^q).bit_count() for p,q in zip(s[0][11:46],vec(z^x^y)))
    if mode=='strict':assert wrong==0
    counts=Counter(o[0] for o in ops)
    del ops
    live=os.environ.get('COUNT_LIVE','1')=='1'
    tot,ccx,Q=native(raw,x,y,seed,live)
    assert Q==nq and ccx==counts['CCX']
    return dict(mode=mode,sha256=sha(raw),prev_sha256=digest(x),next_sha256=digest(y),A=len(x),
                counts=counts,Q=nq,ccx=ccx,shots_per_direction=64*len(x),seed=seed,toffoli_by_direction=tot,count_mode='simulated' if live else 'native static unconditional',
                phase_errors=0,selection_errors=0,scratch_errors=0,word_errors=0,Z_POW=0,
                all_branch_phase_on_trajectory=True,formal_arbitrary_z=mode=='strict',
                random_z_word_bit_errors=wrong,negative_tests_rejected=len(m),mutations=m,
                peak_bytes=peak(),peak_commit=peak_commit(),elapsed=time.monotonic()-t)
def save(path,raw,x,y,mode='strict',seed=120,**kw):
    p=Path(path)
    assert p.resolve().is_relative_to(ROOT)
    receipt=p.with_suffix('.json')
    if p.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if r['sha256']==sha(raw)==sha(p.read_bytes()) and r['prev_sha256']==digest(x) and r['next_sha256']==digest(y) and r['mode']==mode:
            return r
    r=audit(raw,x,y,mode,seed)
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes(raw)
    assert sha(p.read_bytes())==r['sha256']
    r.update(path=str(p.resolve().relative_to(ROOT)),**kw)
    dump(receipt,r)
    print(p,r['ccx'],r['Q'],r['random_z_word_bit_errors'],round(r['elapsed'],2),peak(),flush=True)
    return r
def champion():
    path=P100/'release/submission.npz'
    with np.load(path,allow_pickle=False) as z:w=z['angle_words']
    assert digest(w)=='b2de11d08d8580ee3645072129a6c858b43492a9cec0009547bf3987a88153cd'
    return w
def ends(w,k):
    return (w[:,k*5-5:k*5] if k else np.zeros_like(w[:,:5])),w[:,k*5:k*5+5]
if __name__=='__main__':
    w=champion()
    for k in range(15):
        p=P100/f'release/angle_k_{k}.kmb'
        rec=ROOT/f'champion/original_{k}.json'
        if rec.exists() and json.loads(rec.read_text())['sha256']==sha(p.read_bytes()):continue
        r=audit(p.read_bytes(),*ends(w,k),'trajectory' if k else 'strict',12000+k)
        dump(rec,r|dict(path=str(p)))
        print(k,r['ccx'],r['random_z_word_bit_errors'],r['elapsed'],peak(),flush=True)


