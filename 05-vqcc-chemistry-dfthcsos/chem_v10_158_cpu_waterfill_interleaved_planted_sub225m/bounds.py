# SPDX-License-Identifier: Apache-2.0
from summary import *
from t_hyperplane import detect_invariant_controls,contract_general
from emit import fixture
import itertools
def rank(x,y):
    return [len(contract_general(x^y,low_bits=4)[1]),len(detect_invariant_controls(x,y)['planted_high_masks'])]
def test():
    out={}
    for m,entries in GRIDS.items():
        for p in entries:
            assert sum(p)==30-m
            d=out[str(p)]={}
            for suffix,x,y,extra in fixture(1408,p):
                if not extra:continue
                got=rank(x,y);assert got==[m,35-m if extra['shared'] else 5]
                d[suffix]=got
    for p in range(7):
        d=1<<p;z=np.arange(-32,32)
        x=np.linspace(-32.499,31.499,1024)[:,None]
        r=np.arange(d);t=choices(x,d,r)
        assert np.all(t%d==r) and t.max()<=31 and t.min()>=-32
        assert np.allclose(abs(t-x),abs(x[:,:,None]-z[(r[:,None]+32)%d+d*np.arange(64//d)]).min(2))
    arr=np.arange(1408)//16;rng=np.random.default_rng(8158);car=make_car5_rows(1408)
    H=rng.integers(64,size=(88,5),dtype='u1')[arr]
    def ep(p,L=H):
        mask=((1<<np.array(p))-1).astype('u1')
        t=(rng.integers(64,size=(1408,5),dtype='u1')&~mask)|(L&mask)
        return t|((car^(t>>5))<<6)
    p=[0,0,2,6,6];q=[0,0,0,5,5];r=[0,1,1,6,6]
    x=ep(p);y=ep(p)
    witness=dict(nested_up_no_lookahead=rank(ep(q),ep(p)),nested_down=rank(ep(p),ep(q)),crossed_equal_budget=rank(ep(p),ep(r)),same_width=rank(x,y),
                 identically_equal=rank(x,x),zero_residues=rank(ep(p,np.zeros_like(H)),ep(p,np.zeros_like(H))))
    assert witness['same_width']==[16,19] and witness['nested_down']==witness['nested_up_no_lookahead']==[20,15]
    assert witness['crossed_equal_budget']==[17,18] and witness['identically_equal'][0]==0 and witness['zero_residues'][1]==5
    print(witness)
    return dict(profiles=out,witness=witness,ordered_profile_counts={m:sum(sum(p)==30-m for p in itertools.product(range(7),repeat=5)) for m in GRIDS})
def bounds():
    result=read('waterfill_analysis.json');result['rank_tests']=test()
    for name in NAMES:
        for cont in ('7bit','continuous'):
            key=name+'_'+cont
            z=dict(np.load(old/'chem'/('diag_'+key+'.npz')))
            s=np.sort(z['h'].sum(0))[::-1];s/=s.sum()
            a=result[key];a['edge_fractions']=s
            for title in ('P7','P9','P11','P11x'):
                for shared in (False,True):
                    ms=LAY[title];p=widths(ms,shared)
                    n=5*len(ms);target=p.sum()
                    # Dropping precedence and batch quotas leaves separable convex integer water filling.
                    # Only the n lightest edges need be eligible by the rearrangement inequality.
                    increments=(3*s[-n:,None]*4.**np.arange(6)).ravel()
                    take=np.argsort(increments)[:target];v=np.bincount(take//6,minlength=n)
                    lower=1+increments[take].sum()
                    assert abs(lower-(s@4.**np.r_[np.zeros(75-n,int),v]))<1e-11
                    profile_floor=[float(s@4.**np.sort(schedule_p(ms,i,shared))) for i in range(3)]
                    r=a['layouts'][title]['fixed_'+('S' if shared else 'I')]
                    assert r['best']['ratio']>=lower-1e-10
                    r['bound']=dict(relaxed_dp=lower,p=v,gain_ceiling_schur=r['schur']/lower,profile_floors=profile_floor)
                    if title=='P11' and cont=='continuous':print(key,shared,r['bound'])
    g.safe_dump_json('waterfill_analysis.json',result)
if __name__=='__main__':bounds()

