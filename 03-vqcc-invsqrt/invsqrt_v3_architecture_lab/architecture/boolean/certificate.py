"""Specialized lower bound for methods that expose all leaf indicators.
The computed minima do not constrain arbitrary XOR-AND networks.
"""
from joint_search import *
from selected import choice
from rank import rank
from overlap import envelope9
import overlap
from pathlib import Path
import tempfile

def certify():
    angles=read(HOME/'angles.json')
    net=choice()
    tbl,n=unpack(net)
    # Rebuild the legal masks for the actual fitted angles, with NO
    # constraint from either decoder. Compile in our own folder.
    original=overlap.ROOT
    try:
        overlap.ROOT=HOME
        cpp=HOME/'overlap.cpp'
        source=(BASE/'overlap.cpp').read_bytes()
        save('certificate.json',dict(angles_delta=angles['delta']))
        if not cpp.exists():cpp.write_bytes(source)
        assert cpp.read_bytes()==source
        B=envelope9(2,mb=5,rb=5,db=4,mode=0)
    finally:
        overlap.ROOT=original
    assert np.take_along_axis(B,tbl[:,:,:,None]+22,axis=3).min()==angles['min_slack']
    np.savez_compressed(HOME/'legal.npz',B=B)
    # Unreachable cells are wholly unrestricted. Each real cell must
    # choose a single t=-19..7 and can take any positive-margin option.
    masks=np.zeros(B.shape[:3],np.uint32)
    for t in range(-19,8):
        masks|=(B[:,:,:,22+t]>0).astype(np.uint32)<<(12-t)
    inactive=B.min(axis=3)==(1<<60)
    masks[inactive]=np.uint32(0xffffffff)
    assert np.all(masks!=0)
    fn=kernel()
    bounds={}
    for mode in ('flat','all','upper','half','mixed','curve'):
        tree=best(fn,aligned(masks.ravel(),shifts(mode)))
        _,count=expand(tree)
        bounds[mode]=count
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,norm,q,d,g=inputx(x)
    out,z,a,K,R,T,r,_,_=first9(g,d,True,tbl)
    pre=[(z>>1,9),(a,10),(q&127,7),(k,4),(np.ones_like(k),1)]
    # Only the constant, 9 prefix, 7 q, 4 k and up to 7 independent
    # residual digits: a mod 8 is affine in z,q. This is a global upper
    # bound, with tightness witnessed by the sample.
    assert rank(pre)==28
    code=(np.minimum(np.abs(z)>>3,31)<<9)+(((a+512)>>5)<<4)+((d-256)>>4)
    leaves=[]
    def visit(t,bits):
        if isinstance(t,int):
            leaves.append((bits.astype(int),1));return
        j,l,h=t
        sel=(code>>j)&1
        visit(l,bits&(1-sel))
        visit(h,bits&sel)
    visit(net['binary_tree'],np.ones_like(code))
    active=int(sum(bool(a.any()) for a,b in leaves))
    witness=rank(pre+leaves)-rank(pre)
    known=read(HOME/'q36/cost.json')
    post=[(z>>1,9),(R,14),(q&127,7),(k,4),(np.ones_like(k),1)]
    # R is even. At the reverse boundary at most 13+9+7+4+1
    # directions are available. Each active leaf has a distinct
    # indicator on legal inputs, independent of all the others.
    assert rank(post)==34
    effective=min(bounds.values())
    assert 2*effective-28-34>known['strict_budget']
    result=dict(leaf_minima=bounds,real_cells=int((~inactive).sum()),decoder_constraints=False,
       allowed_t=[-19,7],entry_rank=28,selected_leaves=n,active_sample=active,
       selected_leaf_rank_increment=witness,forward_bound_upper_offset=bounds['upper']-28,
       minimum_over_six=effective-28,reverse_entry_rank=34,
       two_pass_minimum=2*effective-28-34,
       two_pass_score_floor=36*(987+313.25+angles['charge']+2*effective-28-34),
       strict_budget=known['strict_budget'],margin=angles['min_slack'],
       assumptions='Fixed angles, 14-bit cells, same correction in both directions. One constant per reachable leaf after one of six offsets. Single-bit tests. All leaf flags in affine span of wires visited in each direction. Clean boundaries. No claim for unrestricted circuits or conditionally clean controls.')
    print(result,flush=True)
    save('bounds.json',result)
if __name__=='__main__':certify()

