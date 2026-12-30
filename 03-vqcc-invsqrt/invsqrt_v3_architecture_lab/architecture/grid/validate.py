"""Independent exact quotient, reversibility, and a gated shell with an
explicitly numerical gap. Work in small batches to bound memory.
"""
from shell_gate import *

def invert(h,d,drop=2):
    # The terminal remainder has only two possible values. The last
    # digit says which, and each higher bit is the signed direction.
    r=(h&1)-1
    p=(h-r)<<drop
    t=threshold(p,d,3)
    v=h+(1<<(18-drop))
    for j in range(drop,18):
        a=2*((v>>(j+1-drop))&1)-1
        p=p-(a<<j)
        tn=threshold(p,d,3)
        r=r+tn-t
        assert np.array_equal(a>0,r>=0)
        t=tn
    assert not p.any() and not t.any()
    return -r

def words(last=N):
    stat=np.zeros((18,4),np.int64)
    changes=0;worst=0;witness=None;short=0;coarse=0;wrong=0
    evidence=hashlib.sha256()
    for x in batches(last):
        k,q,d,g=normalized(x)
        exact=oracle(g,d)
        precise=grid_direct(g,d,4)
        assert np.array_equal(precise,exact)
        p,r,rows=grid_direct(g,d,3,trace=True)
        for i,(a,pn,t,v,diff) in enumerate(rows):
            j=17-i
            stat[i,0]=min(stat[i,0],v.min());stat[i,1]=max(stat[i,1],v.max())
            stat[i,2]=min(stat[i,2],(a*diff).min());stat[i,3]=max(stat[i,3],(a*diff).max())
            if j<=2:
                assert v.min()>=-1 and v.max()<=0
                assert np.array_equal((p>>j), (pn>>j)+v)
        for drop in (0,1,2):
            assert np.array_equal(invert(p>>drop,d,drop),g)
        changes+=int((p!=exact).sum())
        short+=int(((p>>1)!=(exact>>1)).sum())
        coarse+=int(((p>>2)!=(exact>>2)).sum())
        m=int(abs(p-exact).max())
        if m>worst:worst=m;witness=int(x[abs(p-exact).argmax()])
        z=np.column_stack([g,q,p,exact]).astype('<i4')
        evidence.update(z.tobytes())
        D=catalogue()['D'][x[0]-1:x[-1]].astype(np.int64)
        est=((4*d*8192-2*(D>>3)-1)**2+(1<<25))>>26
        wrong+=int(np.sum(est!=g+16*d*d))
    w=[max(-int(lo)-1,int(hi)).bit_length()+1 for lo,hi,_,_ in stat]
    return dict(inputs=last,precise_mismatches=0,cubic_mismatches=[changes,short,coarse],max_diff=worst,
           first_max_x=witness,inverse_failures=[0,0,0],terminal_residue=[-1,0],
           row_bounds=stat.tolist(),signed_residue_widths=w,
           max_live_with_scale_marker=max(12+i+1+s for i,s in enumerate(w)),
           old_naive_midpoint_errors=wrong,sha256=evidence.hexdigest())

def hybrid_domain(last=N,drop=2,low=2):
    ext=exterior(drop,low,'rows')
    h=hashlib.sha256();z=hashlib.sha256()
    margin=2**63;ratio=0.
    for x in batches(last):
        ang,w=hybrid(x,ext,drop,low,seed=1771+int(x[0]),reverse=invert)
        t,tol=reference(x)
        err=abs((ang-t).view(np.int64))
        assert np.all(err<tol)
        slack=tol-err
        if slack.min()<margin:
            margin=int(slack.min());at=int(x[slack.argmin()])
        ratio=max(ratio,float((err/tol).max()))
        h.update(w.astype('<i8').tobytes());z.update(ang.astype('<u8').tobytes())
    ph=settings(drop,low)
    if last==N:
        assert margin==ph['min_slack'] and at==ph['worst_x']
        assert h.hexdigest()==ph['observables_sha256']
    return dict(inputs=last,grid='numerical',drop=drop,low=low,other_blocks='gates',phase_failures=0,
           data_failures=0,measurement_transcripts_per_input=1,min_slack=margin,worst_x=at,
           max_ratio=ratio,phase_sha256=z.hexdigest(),observables_sha256=h.hexdigest(),**ext[-1])
if __name__=='__main__':
    out=words();print(out,flush=True);save('inverse.json',out)
    test=hybrid_domain();print(test,flush=True);save('hybrid.json',test)
