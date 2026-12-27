"""Rebuild the largest 500 eigenmodes from the checked raw tensor. Reproduce the 26-group graph-aligned start.
Capture only the peer initializer's two local (U,W) results. No prior angles, payloads, or saved roots."""
from codebook import *
import inspect,importlib
sys.path.insert(0,str(HERE.parent/'scripts_neon'))
ne=importlib.import_module('05_tied_902_3452_real76_and_rtx5050_budget')
def root():
    from scipy.linalg import eigh
    M,A,g0=official_packed()
    m2=np.vdot(M,M)
    d,Q=eigh(M.T,subset_by_index=(len(M)-500,len(M)-1),overwrite_a=True,check_finite=False,driver='evr')
    del M
    Q*=np.sqrt(np.maximum(d,0))
    return dict(L500=Q[:,::-1].copy(),frob_M2=m2)
def run():
    label='26x127x16_shear_902_3452'
    q=ne.build_quotient_map(label)
    idx,_=addr(26)
    assert np.array_equal(q['tie'],idx[76:].reshape(26,127)-76)
    # Restrict the peer function to in-memory inputs. Add readout of the two states before it discards them.
    src=inspect.getsource(ne.real76_polar_quartimax_alignment)
    assert src.count('Y_list.append(Wr.T @ Zr)')==1
    src=src.replace('Y_list = []','Y_list = []; weights = []')
    src=src.replace('Y_list.append(Wr.T @ Zr)','Y_list.append(Wr.T @ Zr); weights.append(Wr.copy())')
    src=src.replace('Y = np.vstack(Y_list)','capture.append((U.copy(),np.stack(weights))); Y = np.vstack(Y_list)')
    env=dict(np=np,N=76,capture=[]);exec(src,env)
    t0=time.process_time()
    L=root();print('root',time.process_time()-t0,peak(),flush=True)
    stats=env['real76_polar_quartimax_alignment'](L,q)
    del L
    out=dict(estimate=stats,inputs=[],peak=peak(),cpu=time.process_time()-t0)
    for k,(u,w) in enumerate(env['capture']):
        path=HERE/('r2_q10start'+str(k)+'.npz')
        np.savez(path,U=u,W=w,tie=q['tie'])
        out['inputs'].append(sha(path))
    assert len(out['inputs'])==2
    save('r2_q10seed.json',out);print(out,flush=True)
if __name__=='__main__':run()
