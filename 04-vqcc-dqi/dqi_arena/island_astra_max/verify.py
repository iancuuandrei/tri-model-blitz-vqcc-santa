"""Independent test cases built from positions and polynomial-basis magnitudes."""
import itertools
from pathlib import Path
import math
import time
import numpy as np
import kickmix as km
from field import Field, weight_law


def sample(m,t,shots,seed,uniform=False):
    rng = np.random.default_rng(seed)
    n = (1<<m)-1
    law = None if uniform else weight_law(t,m,(1<<(m-1))-(1<<(m//2-1)))
    counts = rng.choice(t+1,size=shots,p=law)
    pos = np.full((t,shots), 0, np.int32)
    for k in range(shots):
        pos[:,k] = rng.choice(n,t,replace=False)
    val = rng.integers(1,n+1,(t,shots),dtype=np.int32)
    val[np.arange(t)[:,None]>=counts[None,:]]=0
    return pos,val


def exhaustive(m,t):
    n = (1<<m)-1
    pos,val=[],[]
    for w in range(t+1):
        for p in itertools.combinations(range(n),w):
            for v in itertools.product(range(1,n+1),repeat=w):
                pos.append(p+(0,)*(t-w))
                val.append(v+(0,)*(t-w))
    return np.array(pos,np.int32).T, np.array(val,np.int32).T


def syndromes(m,pos,val):
    # Build log/antilog independently via kickmix's public field class.
    gf = km.GF2Field(m,modulus={3:0xb,6:0x43,12:0x1053}[m],primitive_element=2)
    n = (1<<m)-1
    ex = np.array([gf.pow(2,i) for i in range(n)],dtype=np.int32)
    lg = np.zeros(n+1,dtype=np.int32)
    lg[ex] = np.arange(n)
    e = lg[val]
    h = []
    for _ in range(2*len(val)):
        e = (e+pos) % n
        h.append(np.bitwise_xor.reduce(np.where(val!=0,ex[e],0),axis=0))
    return np.array(h)


def expected(m,pos,val,record):
    sign = np.zeros(val.shape[1],dtype=bool)
    for ps,vs in zip(pos,val):
        for k in range(m):
            sign ^= record[m*ps+k,np.arange(len(ps))]&(((vs>>k)&1)!=0)
    return sign


def simulate(c,m,pos,val,seed=919,record=None,names=('s','c'),check_record=True):
    shots=pos.shape[1]
    h = syndromes(m,pos,val)
    w = np.count_nonzero(val,axis=0)
    rng = np.random.default_rng(seed)
    if record is None:
        record=rng.integers(0,2,(m*((1<<m)-1),shots),dtype=bool)
    target=expected(m,pos,val,record)
    sim=km.Simulator(shots,seed=seed)
    sim.use_same_registers_as(c)
    data = (((h[:,None,:]>>np.arange(m)[None,:,None])&1)!=0).reshape(-1,shots)
    sim.write_across_shots(names[0],data)
    sim.write_across_shots(names[1],record)
    t0=time.perf_counter()
    sim.do(c)
    elapsed=time.perf_counter()-t0
    phase=sim.read_phase_flipped_across_shots()
    bad_phase=phase!=target
    bad_s=(sim.read_across_shots(names[0])!=data).any(axis=0)
    other=[km.q(i) for i in range(len(data),c.num_qubits)]
    dirty=sim.read_across_shots(other).any(axis=0) if other else np.zeros(shots,bool)
    if check_record:
        assert np.array_equal(sim.read_across_shots(names[1]),record)
    return dict(phase=bad_phase,syndrome=bad_s,scratch=dirty,error=bad_phase|bad_s|dirty,
                weight=w,elapsed=elapsed)



def confidence(k,n):
    """Solve log BinomialCDF(k;n,p) = -128 ln(2), stable at confidence 1-2^-128."""
    if k==0:
        return -math.expm1(-128*math.log(2)/n)
    if k==n:
        return 1.
    from scipy.special import betaincinv
    return 1-float(betaincinv(n-k,k+1,2.**-128))


def score(q,t,k,n):
    eps=confidence(k,n)
    r=math.log(2)/-math.log(.5+2*math.sqrt(eps)) if eps<1/16 else float('inf')
    return dict(eps_plus=eps,R_eps=r,Q2T=q*q*t,S_dqi=q*q*t*r,
                speedup_vs_2_44e13=2.44e13/(q*q*t*r))


_cases=None

def _one_batch(k):
    c,pos,val,batch,seed=_cases
    return simulate(c,12,pos[:,k:k+batch],val[:,k:k+batch],seed+1+k)


def verify(path,shots=102400,seed=261023832,batch=1024,uniform=False,report=True,jobs=1,loaded=None):
    import hashlib
    tick=time.perf_counter()
    if loaded is None:
        c=km.Circuit.from_file(str(path))
        with Path(path).open('rb') as f:
            digest=hashlib.file_digest(f,'sha256').hexdigest()
    else:
        c,digest=loaded
    st=c.operation_statistics()
    assert c.num_registers==2 and st.num_t_like==st.num_z_pow()==0
    assert len(c.register_data['s'])==840 and len(c.register_data['c'])==49140
    print('loaded',digest,c.num_qubits,st,flush=True)
    total={k:[] for k in ('phase','syndrome','scratch','error','weight')}
    elapsed=0.
    pos,val=sample(12,35,shots,seed,uniform)
    import multiprocessing as mp
    from contextlib import nullcontext
    global _cases
    _cases=(c,pos,val,batch,seed)
    jobs=jobs if 'fork' in mp.get_all_start_methods() else 1
    # Inherit a single read-only copy of the parsed KMB across local workers.
    ctx=mp.get_context('fork').Pool(jobs) if jobs>1 else nullcontext()
    with ctx as pool:
        offsets=range(0,shots,batch)
        results=pool.imap(_one_batch,offsets) if pool else map(_one_batch,offsets)
        for k,r in zip(offsets,results,strict=True):
            elapsed+=r['elapsed']
            for key in total:
                total[key].append(r[key])
            if report and ((k//batch)%5==4 or k+batch>=shots):
                print(min(shots,k+batch),'shots',sum(int(x.sum()) for x in total['error']),
                      'failed',round(time.perf_counter()-tick,2),'s',flush=True)
    _cases=None
    data={k:np.concatenate(v) for k,v in total.items()}
    w=data.pop('weight')
    results=dict(shots=shots,seed=seed,batch=batch,jobs=jobs,law='uniform' if uniform else 'OPI',
                 sha256=digest,Q_peak=c.num_qubits,N_Toffoli=st.num_toffoli_like,N_T=st.num_t_like,
                 instructions=len(c),weight_histogram=np.bincount(w,minlength=36).tolist(),
                 failures_by_weight=np.bincount(w[data['error']],minlength=36).tolist(),
                 failures={k:int(v.sum()) for k,v in data.items()},record_changed=0,
                 simulator_seconds=elapsed,wall_seconds=time.perf_counter()-tick,
                 **score(c.num_qubits,st.num_toffoli_like,int(data['error'].sum()),shots))
    return results


if __name__=='__main__':
    import argparse,json
    ap=argparse.ArgumentParser()
    ap.add_argument('stem',nargs='?',default='dqi_astra')
    ap.add_argument('--shots',type=int,default=102400)
    ap.add_argument('--batch',type=int,default=1024)
    ap.add_argument('--seed',type=int,default=261023832)
    ap.add_argument('--uniform',action='store_true')
    ap.add_argument('--jobs',type=int,default=2)
    args=ap.parse_args()
    res=verify(args.stem+'.kmb',args.shots,args.seed,args.batch,args.uniform,jobs=args.jobs)
    out=Path(args.stem+('.uniform' if args.uniform else '')+'.verify.json')
    out.write_text(json.dumps(res,indent=2)+'\n')
    print(res)

