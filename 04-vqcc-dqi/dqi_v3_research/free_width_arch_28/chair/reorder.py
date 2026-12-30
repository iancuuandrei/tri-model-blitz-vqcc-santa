# SPDX-License-Identifier: Apache-2.0
"""Change first two places as a single PUBLIC order. Same M polynomial.
Diagnose all the fresh and constructed examples before deciding what can be run.
"""
from pair_scan import *
from singular import j,tw,moments
def permutation():
    a=member()
    b=list(a.S3_PLACES);b[:2]=b[1::-1]
    a.S3_PLACES=tuple(b)
    eq(A.s3_tables()[1],a.s3_tables()[1])
    path=ROOT/'chair'/'direct17.py'
    spec=importlib.util.spec_from_file_location('dqi28_reorder',path)
    solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
    solver.A=a;solver.D=a.S3_PLACES
    return a,solver
def examples():
    origin=load(ROOT/'receipts'/'fresh.json')['VERIFIED']['cases']
    art=load(ROOT/'receipts'/'singular.json')['VERIFIED']['construction']
    groups=origin+art;n=len(groups);labels=[];z=[];raw=[]
    cells=np.empty((4096,n),np.uint32);counts=np.zeros(4096,np.int32);h=hashlib.sha256()
    for i,r in enumerate(groups):
        points=r['roots'] if 'roots' in r else r['original_points']
        x=np.array(points,np.int32)[:,None];e=np.array(r['amplitudes'],np.int32)[:,None]
        assert len(set(points))==r['weight'] and x.all() and e.all()
        series=moments(x,e)
        if 'raw' in r:eq(series[:,0],np.array(r['raw']))
        d=tw.locator(I[x])
        f=j.series(d[::-1],series[::-1],70)
        assert not f[35:].any()
        p=f[:35][::-1]
        z.append(np.vstack((d,p)).T);raw.append(series.T)
        for pt,amp in zip(points,r['amplitudes'],strict=True):
            cells[pt,counts[pt]]=(i<<12)|amp;counts[pt]+=1
        tape,hist,c=A.ref.all_digits(A.sq(series[::-1]))
        dd,aa,c2=A.ref.reverse_order(tape);eq(c,c2)
        assert c[0]==len(x)
        eq(A.SQRT[dd],mul(d,int(A.SQRT[dd[-1,0]])))
        orig=np.vstack((d,p)).T.astype(np.uint16)
        twisted=make_A(A.sq(orig).astype(np.uint16),A.sq(series.T).astype(np.uint16))
        eq(aa,mul(twisted[:,36:].T.astype(np.int32),dd[-1]))
        labels.append(dict(index=r.get('row',i),weight=len(x),blocks={str(k):int(v) for k,v in hist.items()}))
    for k in range(1,4096):
        h.update(int(counts[k]).to_bytes(4,'little'));h.update(cells[k,:counts[k]].tobytes())
    return np.vstack(z).astype(np.uint16),np.vstack(raw).astype(np.uint16),(cells,counts,n,h.hexdigest()),labels
def order_check():
    a,solver=permutation()
    x,raw,oracle,lab=examples()
    v,_=padded(x,A.build_padding_family())
    d,p=v[:,:36].T.astype(np.int32),v[:,36:].T.astype(np.int32)
    bad1,old,k=A.s3_diagnose_and_convert(d,p,True)
    bad2,new,k2=a.s3_diagnose_and_convert(d,p,True)
    eq(k[:,~(bad1|bad2)],k2[:,~(bad1|bad2)])
    for c,u,w in zip(lab,old,new,strict=True):c.update(archived=u,swapped=w)
    print('VERIFIED tests',lab[:3],old,new,flush=True)
    return solver,x,raw,oracle,lab

def additional(q,tape):
    assert not tape
    x,raw,oracle,lab=examples()
    return x,x,raw,oracle,dict(numerator='P',domain='3 fresh domain failures and 8 explicit witnesses, supplied DP')
def main():
    q='--fast' in sys.argv
    solver,x,raw,oracle,lab=order_check()
    if q:return
    assert all(r['swapped']=='ok' for r in lab)
    # Eleven actual gate tests in addition to the complete preceding cohort.
    def reference_swap(v):
        d,p=v[:,:36].T.astype(np.int32),v[:,36:].T.astype(np.int32)
        f,why,k=solver.A.s3_diagnose_and_convert(d,p,True)
        assert not f.any()
        return np.vstack((d,k)).T.astype(np.uint16),[],{'ok':len(f)}
    extra=integrated(False,False,876,kernel=solver.convert_gates,make_input=additional,
                     word_oracle=reference_swap)
    normal=integrated(False,False,876,kernel=solver.convert_gates)
    assert normal['total_T']==extra['total_T']==145683
    prior=load(ROOT/'receipts'/'pair_scan.json')['VERIFIED']
    for k in ('raw_sha','source_sha','padded_sha','scan_sha','scan','opening','ledger','sign_lane_pairs'):
        assert normal[k]==prior[k],k
    finish('reorder',dict(order=list(solver.D),details=lab,extra=extra,physical=normal),
            scope='Fixed public first transposition, unchanged M. Supplied DP, no general solution for all singularities or q-tape jumps.')
if __name__=='__main__':main()
