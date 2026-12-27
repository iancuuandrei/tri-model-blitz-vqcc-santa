# SPDX-License-Identifier: Apache-2.0
"""Replay the same original draw and a separate weight-stratified test.
Uses the native simulator's independent measurement randomness."""
from pathlib import Path
import numpy as np
import sys,os,struct,json,hashlib,subprocess,re
from gen_inputs import load_official,GF2Field
from qualify import sha,load
w=Path(__file__).resolve().parents[1]
r=w/'fix';e=r/'evidence';tmp=r/'tmp'
native=w/'tools/kmbsim_wide.exe'
h=load(w/'evidence/official-2.json')['circuit_sha256']
def put(name,row):
    with (e/(name+'.json')).open('x') as out:json.dump(row,out,indent=2)
def fixture():
    # Find the exceptional weight without using the candidate as input.
    V=load_official(); spec=V.ProblemSpecDQI.benchmark_instance()
    probs=V.optimal_dqi_weights(spec.m,spec.max_errors,spec.degree,spec.r)**2
    seed=V._initial_seed(h,'fusion-proof-B')
    rngs=np.random.SeedSequence(seed,pool_size=8).generate_state(8*400,dtype=np.uint64).reshape(-1,2,4)
    weights=np.concatenate([np.random.default_rng(int.from_bytes(rs[0],'little')).choice(len(probs),size=256,p=probs) for rs in rngs])
    low=np.flatnonzero(weights<18);assert len(low)==1
    n=int(low[0]);batch,idx=divmod(n,256)
    print('Previous draw, one case below weight 18',n,batch,idx,weights[n],flush=True)
    syn,mbuc,ph=V.sample_shots(spec,V.FieldTables(GF2Field(12)),np.random.default_rng(int.from_bytes(rngs[batch,0],'little')),256,probs)
    def pack(s,m,p):
        return s.astype('<u2').tobytes()+m.astype('<u2').tobytes()+bytes([int(p)])
    block=b''.join(map(pack,syn,mbuc,ph))
    with (w/'tmp/draw-b-original.bin').open('rb') as raw:
        raw.seek(20+batch*len(block))
        assert raw.read(len(block))==block
    degree=12;N=2048;D=4095
    rnd=np.random.default_rng(202612261413)
    powers=np.zeros(D,np.int64);logs=np.zeros(D+1,np.int64)
    x=1;F=GF2Field(12)
    for i in range(D):
        powers[i]=x;logs[x]=i;x=F.mul(x,2)
    assert x==1 and len(set(powers))==D
    stressfile=tmp/'regression.bin';group=[]
    with stressfile.open('xb') as f:
        f.write(b'DQIB'+struct.pack('<4I',N,70,D,12));f.write(block)
        for i in range(N-256):
            t=14+(i%22);group.append(t)
            inds=rnd.choice(D,t,replace=False);values=rnd.integers(1,D+1,size=t)
            masks=rnd.integers(0,D+1,size=D)
            weighted=powers[(logs[values]+np.arange(1,71)[:,None]*inds)%D]
            s=np.bitwise_xor.reduce(weighted,axis=1)
            desired=int(np.bitwise_xor.reduce(values & masks[inds])).bit_count() & 1
            f.write(pack(s,masks,desired))
    assert stressfile.stat().st_size==20+8331*N
    d=dict(previous_circuit_sha256=h,draw='fusion-proof-B',draw_weight_below_18=low.tolist(),weight=int(weights[n]),zero_based_index=n,
           original_batch=batch,original_lane=idx,fixture_first_256='actual B batch with the low-weight syndrome',extra_weight_range=[14,35],
           extra_count=len(group),extra_seed=202612261413,per_weight={str(i):group.count(i) for i in range(14,36)},
           shots=N,sha256=sha(stressfile),measurement_stream='native simulator offset 321, independent from official measurements')
    put('regression-input',d)
def check():
    fixture=load(e/'regression-input.json');target=fixture['original_lane']
    file=tmp/'regression.bin';assert sha(file)==fixture['sha256']
    info=load(r/'src/stack/lowering.json')
    paths={'extended':r/'src'/info['selected'],'previous':w/'src/stack/local/merged.kmb','baseline':w.parent/'dqi_neon_elliptic_sub300b/stack/local/out.kmb'}
    report={}
    for variant,path in paths.items():
        name='regression-'+variant
        if not (e/(name+'.json')).exists():
            expected=load(path.with_suffix('.resources.json'))['sha256'];assert sha(path)==expected
            env=dict(os.environ,KMBSIM_SEED_OFFSET='321');env.pop('KMBSIM_STOP',None)
            log=e/(name+'.log')
            with log.open('xb') as err:
                p=subprocess.run([native,'verify',path,file],stdout=subprocess.PIPE,stderr=err,check=True,env=env)
            q=json.loads(p.stdout);assert q['shots']==2048
            errs=[(kind,int(s)) for kind,s in re.findall(r'(value|phase) error: batch 0 shot (\d+)',log.read_text())]
            assert len(errs)==q['value_errors']+q['phase_errors']
            rec=dict(circuit_sha256=expected,inputs=fixture['sha256'],original_value_error=('value',target) in errs,
                  original_phase_only_error=('phase',target) in errs,errors_in_original_batch=sum(i<256 for _,i in errs),
                  extra_errors_by_weight={str(t):sum(i>=256 and 14+(i-256)%22==t for _,i in errs) for t in range(14,36)},**q)
            put(name,rec)
        rec=load(e/(name+'.json'))
        report[variant]=rec
        print(variant,rec,flush=True)
    assert report['previous']['original_value_error'] and report['baseline']['original_value_error']
    assert report['extended']['value_errors']==report['extended']['phase_errors']==0
    put('regression',report)
if __name__=='__main__':
    if sys.argv[1:] == ['fixture']:fixture()
    else:check()

