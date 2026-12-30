# SPDX-License-Identifier: Apache-2.0
from lab import *
cap(151000000)
lib()
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref,costs_prepare as cp
from lambda_floor_polish import context,hprime,factors,read
pins=json.loads((V/'raw_replay.json').read_text())['inputs']
for k,p in dict(FCIDUMP=ref.PACKAGED_FCIDUMP,shifts=ref.PACKAGED_FIXED_SHIFTS,checker=dm.__file__,parser=ref.__file__,costs=cp.__file__).items():
    assert pins[k]==sha(p),(k,sha(p))
out=W/'raw.json'
results=json.loads(out.read_text()) if out.exists() else {}
t0=time.time()
raw=ref.load_reference(ref.check_fcidump())
fix=ref.load_fixed_shifts()
S=dm.symmetric_from_lower(fix['Hsym_lower'],76).astype(float)
beta=float(fix['H1_I'])-.5*np.trace(S)
base,g0=context()
print('loaded',time.time()-t0,peak(),flush=True)
assert np.allclose(raw['h1_thc']-raw['electrons']*.5*S+beta*np.eye(76),base,rtol=0,atol=1.e-10)
todo={k+'_source':p for k,p in inputs.items()}
if len(sys.argv)>1:todo['20_source']=V/'checkpoints/24_63_20.npz'
if len(sys.argv)>1:todo.update({p.stem:p for p in sorted((W/'fits').glob('*.npz'))})
for key,p in todo.items():
    if results.get(key,{}).get('sha256')==sha(p):continue
    z,u,w,o,one=read(p)
    start=time.time()
    if one is not None:
        m=dm.evaluate_dfthc_angle_words(z['angle_words'],w,o,S,beta,raw,brot=7,tree_edges=z['tree_edges'],energy_upper=ref.UPPER_ENERGY)
    else:
        H=hprime(factors(u,w),o,base)
        vectors=np.vstack((np.linalg.eigh(H)[1].T,u.reshape(-1,76)))
        m=dm.evaluate_dfthc_vectors(vectors,w,o,S,beta,raw,energy_upper=ref.UPPER_ENERGY)
    assert np.isfinite(m['lambda_eff'])
    m.update(sha256=sha(p),source=str(p),shape=w.shape,words=one is not None,peak_bytes=peak(),seconds=time.time()-start)
    m['pass_chemistry']=bool(one is not None and m['gap_in_domain'] and max(m['error_1'],m['error_2'])<=.020 and m['Lambda']>49 and m['E_gap']>3.914898)
    results[key]=m
    save(out,results)
    print(key,*[round(m[x]*1000,7) for x in ('error_1','error_2')],m['lambda_eff'],m['E_gap'],peak(),round(m['seconds'],2),flush=True)
save('raw_pins.json',dict(inputs=pins,peak_bytes=peak(),records=len(results)))


