# SPDX-License-Identifier: Apache-2.0
"""Check all three split-grid folds on the same H packet as the phase simulation."""
from common import *
def main():
    fast="--fast" in sys.argv
    w=dll("project_unit");v=dll("thin");inv=dll("weighted")
    x=inp(fast);n=len(x)
    nd=np.empty_like(x);weighted=np.empty_like(x)
    call(w.reference,x,nd,weighted,np.zeros(16,np.int64))
    if fast:
        p=dll('pencil')
        s=np.empty_like(x);call(p.startS,x,s)
        a=np.empty_like(x);call(p.project7,s,ELEM,COORD,a,np.empty_like(s),np.empty((n,139),np.uint16),np.zeros(84,np.int64))
    else:
        a=get_tower_ref()
        assert sha(nd)==load(HOME/'receipts'/'unit.json')['sha_input']
        assert sha(weighted)==load(HOME/'receipts'/'close.json')['pair_sha']
        assert sha(nd[:102440])==load(HOME/'receipts'/'combined.json')['nd_common_sha']
    del x
    results=[];start=time.monotonic()
    for title,inputs in [('base',nd),('projected',weighted)]:
        digest=hashlib.sha256();hist=np.zeros((2,9),np.int64)
        for pos in range(0,n,2048):
            sl=slice(pos,pos+2048);f=inputs[sl];c=hist[int(pos>=102400)];out=np.empty_like(f)
            call(v.project_thin,f,ELEM,COORD,out,c)
            digest.update(out.tobytes())
            if title=='base':assert np.array_equal(a[sl],out)
            else:
                g=a[sl]
                c0=3331;p=ELEM[g[:,:35]&4088]
                y=p
                for _ in range(3):y=vmul(y,y)
                assert np.array_equal(g[:,:35],out[:,:35])
                assert np.array_equal(COORD[vmul(ELEM[g[:,35:]],y^p^c0)],out[:,35:])
            val=np.empty_like(out);call(inv.unweight9,out,ELEM,val)
            assert np.array_equal(val,f)
            if pos%32768==0 or pos+2048>=n:print("VERIFIED three folds",title,min(pos+2048,n),round(time.monotonic()-start,2),flush=True)
        assert hist[:,:3].sum(axis=0).tolist()==[105*n,175*n,315*n]
        results.append(dict(mode=title,input_sha=sha(inputs),output_sha=digest.hexdigest(),checks=hist[:,:8].tolist()))
    if fast:return
    q=load(HOME/'receipts'/'pencil.json')
    assert [a[3] for a in results[0]['checks']]==[h['groups_with_zero_sum'] for h in q['hist']]
    assert results[0]['output_sha']==q['sha_h9'] and results[0]['checks']==results[1]['checks']
    write('thin',dict(VERIFIED=dict(scope="Classical three-fold computation from N,D at h0 to exact h9, ordinary and weighted, and inverse. Products count excludes Hasse extraction, inversion and routing.",
        weighted=102400,directed=n-102400,ports=results,split_grid_products=[105,175,315],per_input_products=595,
        check_fields=['fold1_mul','fold2_mul','fold3_mul','real_zero_sums','real_degree8','padded_over8','only_padding','groups'],
        errors=0,restoration_errors=0,peak_RSS_bytes=peak()),PROJECTED=dict(cost_at_42_T_per_product=24990,
        first_order_jet_model=198450,full_T=None,peak_Q=None,build=False)))
if __name__=="__main__":main()
