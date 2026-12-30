# SPDX-License-Identifier: Apache-2.0
"""Join the four-jet circuit with the 35-clock synthesis through the point
phase and back. This is a mixed input: 4 jets plus 31 already prepared q
digits. Neither the conversion to this suffix nor free workspace is assumed.
"""
from jet_four import *
from twisted import program,scan_twisted,dense_twisted
import first_column as fc
import head

def combined(s,regs):
    extra={};four(s,regs,extra,False)
    w,stash,_=fc.synth(s,regs)
    return w,(extra,stash),0
def back(s,regs,stash):
    extra,other=stash
    fc.undo(s,regs,other)
    four(s,regs,extra,True);assert not extra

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
            x[i:i+size,:8]=br.change(br.basis('input',70)[:8],w).T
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
    assert ans['pending_at_entry']==2688 and ans['peak_Q']==877
    if quick:return
    control=read(R13/'receipts'/('twisted_dense.json' if dense else 'twisted.json'))['VERIFIED']['physical']
    for k in ('rows','peak_Q','output_sha','scan_T','phase_sha','phase_negative','root_incidents','scan_ops'):assert ans[k]==control[k],k
    if dense:
        for k in ('mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==control[k],k
    assert ans['forward_T']==control['forward_T']+2221
    assert ans['return_T']==control['return_T']+3421
    assert ans['total_T']==241891
    finish14('joint_four_dense' if dense else 'joint_four',dict(physical=ans,
       scope='Starts with four t coefficients of H/(1+t) and 31 later q digits prepared. Includes their joint interfaces, readout phase and full return.'),
       dict(build=False,new_score=None,net_saving=None,missing=['31 later q digits must still be prepared from the jet','coherent jump selection and terminal pivot exceptions','contest qualification']))
if __name__=='__main__':verify_mixed(False)
