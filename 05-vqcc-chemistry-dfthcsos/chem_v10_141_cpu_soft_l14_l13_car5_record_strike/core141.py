# SPDX-License-Identifier: Apache-2.0
import guard140 as gd
import sys,os,time,json,gc
from pathlib import Path
root=gd.WORK_DIR
assert Path.cwd()==root
sys.path.insert(1,str(next(root.parent.glob('chem_v10_140_*'))))
sys.path.insert(2,str(next(root.parent.glob('chem_v10_132_*'))))
gd.setup_apache_paths()
import numpy as np
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref
a98=next(root.parent.glob('chem_astra_gpu98_*'))
grid=next(root.parent.glob('chem_v9_119_*'))/'checks/grid98.npz'
assert gd.sha256_file(grid)==json.loads((a98/'runs/endgame/joint0_1.cpu.json').read_text())['sha256']
cases={'98':grid,'134':gd.INP_134_SUB,'123':gd.INP_123_MARGIN,'three':gd.INP_123_THREE,'pair':gd.INP_123_PAIR111}
pins=dict(FCIDUMP=gd.sha256_file(ref.PACKAGED_FCIDUMP),shifts=gd.sha256_file(ref.PACKAGED_FIXED_SHIFTS),checker=gd.sha256_file(dm.__file__),reference=gd.sha256_file(ref.__file__))
assert pins==json.loads((a98/'runs/endgame/joint0_1.cpu.json').read_text())['input_sha256']
fixed=ref.load_fixed_shifts()
S=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(float)
beta=float(fixed['H1_I'].item())-.5*np.trace(S)
def load(p):
    with np.load(gd.ensure_clean_path(p),allow_pickle=False) as z:
        q,e,w,o=z['angle_words'],z['tree_edges'],z['W'],z['H2_I']
        assert q.max()<128 and q.min()>=0 and q.dtype.kind in 'iu'
        assert all(np.array_equal(z[k],fixed[k]) for k in ('Hsym_lower','H1_I'))
        return q.astype(np.uint8),e.astype(np.int64),w,o-w.sum(1)
def export(name,t):
    q,e,w,o=t
    u=dm.reconstruct_u_vectors(q[76:]/64,e).reshape(*w.shape[:2],76)
    p=root/'tables'/(name+'.npz')
    p.parent.mkdir(exist_ok=True)
    np.savez(p,angle_words=q,tree_edges=e,W=w,H2_I=w.sum(1)+o,U=u,brot=np.array(7),Hsym_lower=fixed['Hsym_lower'],H1_I=fixed['H1_I'])
    return p
def rawinit():
    print('reading FCIDUMP',flush=True)
    inp=ref.load_reference(ref.check_fcidump())
    print('raw parsed',gd.peak_rss_bytes(),flush=True)
    return inp
def official(inp,p):
    q,e,w,o=load(p)
    v=dm.evaluate_dfthc_angle_words(q,w,o,S,beta,inp,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    return dict(**v,pass_all=bool(v['gap_in_domain'] and 3.914898<v['E_gap']<=2*v['Lambda'] and v['Lambda']>49 and max(v['error_1'],v['error_2'])<=.020),sha256=gd.sha256_file(p),peak=gd.peak_rss_bytes())
if __name__=='__main__':
    inp=rawinit()
    out={}
    for name,p in cases.items():
        t=time.monotonic()
        v=official(inp,p)
        q,e,w,o=load(p)
        car=((q>>5)^(q>>6))&1
        print(name,v,time.monotonic()-t,'car',car.sum(),(car!=np.tile(car[:,:5],(1,15))).sum(), 'endpoints',((q%64)==32).sum(),flush=True)
        with np.load(p) as z: print([(k,z[k].shape,str(z[k].dtype)) for k in z.files])
        out[name]=dict(path=str(p),**v)
        gd.safe_dump_json('baselines.json',dict(pins=pins,data=out))
