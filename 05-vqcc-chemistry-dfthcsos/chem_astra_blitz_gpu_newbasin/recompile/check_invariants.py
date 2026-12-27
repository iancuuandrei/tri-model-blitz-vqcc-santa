# SPDX-License-Identifier: Apache-2.0
"""Independent algebra and selected-factor checks against the generated reference."""
from evaluate import *
from rank import canonical,ranks
def check(folder):
    ev=Evaluator()
    f=np.load(Path(folder)/'submission.npz')
    z=f['angle_words']
    b=int(f['brot'])
    assert np.array_equal(f['tree_edges'],edges)
    assert np.max(abs(from_words(z[n:],b).reshape(f['U'].shape)-f['U']))<1e-13
    w=f['W']
    off=f['H2_I']-w.sum(1)
    result,_,_,h,_=ev.eval(f['U'],w,b,ow=z[:n],off=off)
    eig=np.linalg.eigvalsh(h)
    r=abs(w).sum(1)+abs(f['H2_I'])
    assert (r>=abs(off)-1e-12).all()
    excess1=2*np.maximum(eig,0.).sum()
    excess2=.5*(r**2-off**2).sum()
    total=-ev.g0+excess1+excess2
    assert min(excess1,excess2)>=0
    assert abs(total-(2*result['Lambda']-result['E_gap']))<1.e-10
    assert result['pass_metrics']
    assert max(result['error_1'],result['error_2'])<=.01995
    out=dict(checked_npz_sha256=hashlib.sha256((Path(folder)/'submission.npz').read_bytes()).hexdigest(),
          g0=ev.g0,positive_spectrum_term=float(excess1),triangle_slack_term=float(excess2),
          twice_Lambda_minus_gap=total,lambda_eff_floor=float(np.sqrt(-ev.g0*3.914898)),
          selected_ranks=ranks(z,b),packed_pair_metrics=result)
    a=np.load('reference.npz')['d']
    for k in (288,289,290,320,405,540):out['spectral_floor_rank_'+str(k)]=float(np.linalg.norm(a[k:]))
    assert out['spectral_floor_rank_289']>.020>out['spectral_floor_rank_290']
    # Test the radius-sign gauge on arbitrary values including exact zeros.
    for prec in (6,7,8,10):
        rng=np.random.default_rng(39+prec)
        source=rng.integers(0,1<<prec,(256,75))
        source[0,:]=0
        source[1:4,:]=np.array([1,2,3])[:,None]*(1<<(prec-2))
        dest=canonical(source,prec)
        a,c=from_words(source,prec),from_words(dest,prec)
        assert np.max(abs(abs(np.sum(a*c,axis=1))-1))<2.e-13
    out['signed_tree_checks']=4*256
    Path('invariants.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__':check(sys.argv[1])
