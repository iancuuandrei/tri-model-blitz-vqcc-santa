# SPDX-License-Identifier: Apache-2.0
"""Independent checks for the exact orbit, rank-trial ablations and KMB accounting."""
import hashlib,sys,json
from pathlib import Path
import numpy as np
from archive import dump,sha
from symmetry import symmetry,decode_words,deadmask
from chem import pack,step,decode
from kmb import Circuit
from emit import prove
def read(p):return json.loads(Path(p).read_text())
def stats(folder):
    receipt=read(folder+'.proof.json')
    z=np.load(Path(folder)/'submission.npz',allow_pickle=False)
    w=z['angle_words'];acc=np.zeros((len(w),5),dtype=w.dtype)
    for k in range(15):
        p=Path(folder)/f'angle_k_{k}.kmb'
        rec=receipt['loaders'][k]
        assert sha(p)==rec['sha256']
        want=w[:,5*k:5*k+5]
        c=Circuit.from_file(p)
        actual=prove(c,acc^want)
        assert all(rec[key]==v for key,v in actual.items())
        acc=want
    return dict(ccx=receipt['ccx_per_pass'],per_k=[r['ccx'] for r in receipt['loaders']],
        q=receipt['max_qubits'],hmr=sum(r['measurements'] for r in receipt['loaders']),
        ops=sum(r['ops'] for r in receipt['loaders']))
def main():
    ctrl=dict(np.load('guarded.npz'))
    strict=dict(np.load('strict_unchanged_table/submission.npz'))
    best=dict(np.load('best_symmetry_opt/submission.npz'))
    assert strict.keys()==ctrl.keys() and all(strict[k].dtype==ctrl[k].dtype and np.array_equal(strict[k],ctrl[k]) for k in ctrl)
    pre,meta=symmetry('guarded.npz','blocks',0)
    order=np.array(meta['order']);assert np.array_equal(np.sort(order),np.arange(1219))
    assert np.all(order[:76]<76)
    new=(order[76:]-76).reshape(9,127)
    groups=new[:,0]//127
    assert np.array_equal(np.sort(groups),np.arange(9))
    assert np.all(new//127==groups[:,None])
    assert np.all(np.sort(new%127,1)==np.arange(127))
    for k in ['U','W']:
        a=ctrl[k]
        assert np.array_equal(best[k],a.reshape(-1,a.shape[-1])[new])
    assert np.array_equal(ctrl['H2_I'][groups],best['H2_I'])
    for k in ('H1_I','Hsym_lower','tree_edges'):assert np.array_equal(ctrl[k],best[k])
    assert np.all((pre['angle_words']^ctrl['angle_words'][order])%64==0)
    prior=pre['angle_words'];post=best['angle_words'];dm=deadmask(prior,pre['tree_edges'])
    assert np.array_equal(dm,deadmask(post,best['tree_edges']))
    assert not np.any((prior!=post)&~dm)
    a=decode_words(ctrl)[order];b=decode_words(best)
    diff=np.minimum(abs(a-b).max(1),abs(a+b).max(1))
    assert diff.max()<1e-14
    u0=a[76:].reshape(9,127,76);u1=b[76:].reshape(9,127,76)
    x0=best['W'].swapaxes(-1,-2)@pack(u0);x1=best['W'].swapaxes(-1,-2)@pack(u1)
    original=ctrl['W'].swapaxes(-1,-2)@pack(decode_words(ctrl)[76:].reshape(9,127,76))
    xerr=float(abs(x1-original[groups]).max())
    assert xerr<1e-13
    report=dict(control_sha256=sha('guarded.npz'),strict_identical_arrays=True,
        changed_dead=int((prior!=post).sum()),available_dead=int(dm.sum()),gauge_difference=int((prior!=ctrl['angle_words'][order]).sum()),
        moved_rows=int((order!=np.arange(len(order))).sum()),moved_one=int((order[:76]!=np.arange(76)).sum()),
        moved_two=int((order[76:]!=np.arange(76,len(order))).sum()),groups=groups.tolist(),
        gauge_only_high_bit=True,changed_live_after_gauge=0,max_abs_signed_vector_gap=float(diff.max()),
        max_packed_X_gap=xerr,max_packed_X_gap_same_order=float(abs(x0-x1).max()),
        max_U_projector_gap=float(abs(pack(u1)-pack(best['U'])).max()))
    family={f:stats(f) for f in ('strict_unchanged_table','best_symmetry_opt','axis_check','raw_check')}
    report['compiled']=family
    runs={n:read(f'runs/{n}/analysis.json') for n in ('both','axis','rows','gl')}
    for a0,b0 in [('both','rows'),('gl','axis')]:
        assert sha(f'runs/{a0}/factor.npz')==sha(f'runs/{b0}/factor.npz')
        for k in [2,3,4,6,8,9,10,12,13,14]:
            assert sha(f'runs/{a0}/angle_k_{k}.plan')==sha(f'runs/{b0}/angle_k_{k}.plan')
    report['matched_47']={n:r['coded'] for n,r in runs.items()}
    report['row_saving']=family['axis_check']['ccx']-family['best_symmetry_opt']['ccx']
    report['gl_saving']=runs['rows']['coded']-runs['both']['coded']
    report['separate_164_ablation']=read('dc/ablation.json')['totals']
    report['default_dc_saving_in_164']=read('dc/ablation.json')['controlled_saving']
    dump('audit.json',report);print(report)
if __name__=='__main__':main()
