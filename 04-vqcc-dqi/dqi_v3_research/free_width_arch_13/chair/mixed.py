# SPDX-License-Identifier: Apache-2.0
"""Join the two-jet circuit with the 35-clock synthesis through the point
phase and back. This is a mixed input: 2 jets plus 33 already prepared q
digits. Neither the conversion to this suffix nor free workspace is assumed.
"""
from twisted import *
import first_column as fc
import head

def combined(s,regs):
    extra=head.first_pair(s,regs)
    w,stash,_=fc.synth(s,regs)
    return w,(extra,stash),0
def back(s,regs,stash):
    extra,other=stash
    fc.undo(s,regs,other)
    head.last_pair(s,regs,extra)

def assemble(quick):
    data=fixture(quick)
    x=data[:,:70].copy()
    i=0
    for name in ('historical','directed','weighted'):
        source=data6()[COHORTS[name]]
        if quick and name=='weighted':source=source[::79]
        for j in range(0,len(source),4096):
            w=source[j:j+4096,:70].T.astype(np.int32)
            if name=='directed':
                old,good=extraction(w)
                w=w[:,good];eq(old[:,good],x[i:i+len(w[0])].T)
            size=w.shape[1];eq(w[[0,11,45,69]].T,data[i:i+size,176:])
            x[i:i+size,:4]=br.change(br.basis('input',70)[:4],w).T
            i+=size
    assert i==len(x)
    return data,x

def verify_mixed(dense):
    check7();quick='--fast' in sys.argv
    data,x=assemble(quick);want=np.hstack((data[:,70:106],data[:,141:176]))
    roots=int((35-first(want[:,:36].T)).sum())
    opts=dict(source=combined,sink=back,cap=877,solver=late)
    print('PORT',len(x),roots,dense,flush=True)
    if dense:
        oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+544
        ans=program(x[-n:],want[-n:],oracle,roots,True,scanner=dense_twisted,**opts)
    else:
        ans=program(x,want,data[:,176:],roots,'--probe' not in sys.argv,scanner=scan_twisted,**opts)
    assert ans['pending_at_entry']==2520 and ans['peak_Q']==877
    if quick:return
    control=read(ROOT13/'receipts'/('twisted_dense.json' if dense else 'twisted.json'))['VERIFIED']['physical']
    for k in ('rows','peak_Q','output_sha','scan_T','phase_sha','phase_negative','root_incidents','scan_ops'):assert ans[k]==control[k],k
    if dense:
        for k in ('mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==control[k],k
    assert ans['forward_T']==control['forward_T']+529
    assert ans['return_T']==control['return_T']+685
    assert ans['total_T']==237463
    finish13('mixed_dense' if dense else 'mixed',dict(physical=ans,
       scope='Starts with two t coefficients of H/(1+t) and 33 later q digits prepared. Includes their joint interfaces, readout phase and full return.'),
       dict(build=False,new_score=None,net_saving=None,missing=['33 later q digits must still be prepared from the jet','coherent jump selection and terminal pivot exceptions','contest qualification']))
if __name__=='__main__':verify_mixed(False)
