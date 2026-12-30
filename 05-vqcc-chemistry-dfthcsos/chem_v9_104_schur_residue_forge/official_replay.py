# SPDX-License-Identifier: Apache-2.0
"""Invoke unmodified vector evaluator with a read-only memory-mapped FCIDUMP.
The two-body inputs stay fixed, including continuous k212 directions.
"""
from limits import cpu
cpu()
from fixtures import *
from shared_residue import validate,check
import json,time,ctypes
from pathlib import Path
def run(name,bits,rel):
    dest=f'one_{name}_{bits}_{rel}'
    saved=json.loads(Path(dest+'.json').read_text())
    assert digest(dest+'.npz')==saved['sha256']
    with np.load(dest+'.npz') as f:
        words,e,carrier,levels,o=(f[k] for k in ('words','edges','carrier','levels','native_offset'))
    validate(e)
    check(words,levels,carrier,bits)
    one=dm.reconstruct_u_vectors(words/(1<<(bits-1)),e)
    u,w,orig,q,args,ec=load(name)
    h,S,beta,ne,_,X=args
    del args,X
    ref=dict(electrons=ne,ecore=ec,oei=np.load(CACHE/'oei.npy'),tei=np.load(CACHE/'tei.npy',mmap_mode='r'))
    assert np.max(abs(ref['oei']-.5*np.einsum('prrq->pq',ref['tei'])-h))<1e-14
    vectors=np.vstack((one,u.reshape(-1,76)))
    result=dm.evaluate_dfthc_vectors(vectors,w,o,S,beta,ref,energy_upper=UPPER)
    assert abs(result['error_1']*1e3-saved['e1_mHa'])<1e-8
    for k in ('Lambda','E_gap','lambda_eff'):
        assert abs(result[k]-saved[k])<1e-8
    assert result['gap_in_domain'] and result['E_gap']>3.914898 and result['Lambda']>49.
    result.update(peak_bytes=peak(),name=name,bits=bits,relations=rel,license=saved['license'])
    assert peak()<=500000000
    print(dest,result['error_1']*1000,result['error_2']*1000,result['lambda_eff'],peak(),flush=True)
    return result

if __name__=='__main__':
    lo,hi,flags=ctypes.c_size_t(),ctypes.c_size_t(),ctypes.c_uint()
    assert ctypes.windll.kernel32.GetProcessWorkingSetSizeEx(
        ctypes.c_void_p(-1),ctypes.byref(lo),ctypes.byref(hi),ctypes.byref(flags))
    assert flags.value&4 and hi.value<=447000000
    data={'license':'# SPDX-License-Identifier: Apache-2.0','hard_working_set_limit':hi.value}
    for name in sys.argv[1].split(','):
        for bits in map(int,sys.argv[2].split(',')):
            for rel in map(int,sys.argv[3].split(',')):
                data[f'{name}_{bits}_{rel}']=run(name,bits,rel)
                Path('official.json').write_text(json.dumps(data,indent=2))
