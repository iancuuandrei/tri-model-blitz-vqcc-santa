# SPDX-License-Identifier: Apache-2.0
"""What would a simultaneous affine read of the missing operands require?
Rank witness on actual samples for each join of the reassociated tree."""
from local4 import *
from live import live
from nine import frames,stops
from tree_ranks import append
def main():
    ix,bank=frames(live(18)[99000:102400],fixture(18)[99000:102400,0])
    assert len(ix)>=2048
    for m in bank:bank[m]=bank[m][:,:2048].astype(np.int32)
    d,_,e=ag.decode(bank[18],18)
    assert (d[0]==1).all()
    pairs=rec4('pricepath')['PROJECTED']['selection']['floor']['tree']
    def rank(*arrays):
        b={}
        for z in arrays:append(b,z.astype('<u2'))
        return len(b)
    rows=[]
    for i,k,b,price in pairs:
        if k-i==1:continue
        assert i==18 and k in stops
        a,q,y=ag.decode(bank[k],k)
        m=2*(k-18);n=2*(b-k)
        x=e[m:m+n];h=e[:m]
        w=prod(a,h)[m:m+n]
        delta=ag.solve(w,a,n)
        bias=ag.solve(w,d,n)
        eq(ag.solve(prod(a,x^delta)[:n],d,n),y[:n])
        eq(ag.solve(prod(d,y[:n])[:n],a,n)^delta,x)
        # Current numerator, previous row and original unmodified suffix.
        state=ag.encode(a,q,e[m:])
        r=I[a[:1]]
        basis=np.vstack((state,r))
        def rk(*xs):return rank(basis,*xs)
        q0=d[1:n]
        # Supplementary observation: alternative placement after scaling.
        output=np.vstack((state[:2*k+1],y[:n],e[m+n:],r))
        tab=dict(raw_state=rank(state),with_reciprocal=rk(),with_old_den=rk(q0),
          with_raw_correction=rk(w),with_prebias=rk(delta),with_postbias=rk(bias),
          with_old_den_and_bias=rk(q0,delta),with_early_prefix_and_den=rk(h,q0),
          post_state_and_bias=rank(output,bias),single_lower=rank(basis,delta[:1]),
          two_lower=rk(delta[:2]))
        rows.append(dict(start=i,at=k,end=b,n=n,all_nonzero=pop(w.any(axis=0)),rank=tab,
            witness_sha=sha(np.vstack((basis,w,delta,bias,q0)).astype('<u2'))))
        print('VERIFIED',k,n,tab,flush=True)
    assert len(rows)==8
    homogeneous=2*sum(12+42*x['n']+96*ag.crossings(x['n']) for x in rows)
    limits={}
    for b in (300,295,290):
        avail=budget3(889,b)-67704
        limits[b]=dict(total_T=avail,remaining_after_triangles=avail-homogeneous,
            max_additional_M_per_sense=math.ceil((avail-homogeneous)/84)-1)
    print('PROJECTED',homogeneous,limits)
    done4('offsets',dict(joins=rows,chosen_indices=sha((ix[:2048]+99000).astype('<u4')),
         scope='On 2048 true regular inputs. Simultaneous fixed affine access only. Rank excludes the control, constant on this sample.'),
        dict(homogeneous_T=homogeneous,limits=limits,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
