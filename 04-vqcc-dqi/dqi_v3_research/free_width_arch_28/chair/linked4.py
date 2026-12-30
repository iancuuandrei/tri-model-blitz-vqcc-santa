# SPDX-License-Identifier: Apache-2.0
"""Astra's public linear forms and shared deflation in an independent
namespace, using the transposed first two fixed quadratic places."""
from types import FunctionType
from reorder import permutation,order_check,additional
from joint4 import *
def joined(solver):
    path=ROOT/'max_cross'/'check.py'
    assert digest(path)=='dc07fd9f35413ef9342e450bcb5a69db67ace3a2b8a0e682a980ab61d9c0eeed'
    sp=importlib.util.spec_from_file_location('dqi28_cross',path)
    mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
    mod.d=solver;mod.D=solver.D;mod.A=solver.A
    return FunctionType(solver.convert_gates.__code__,
        dict(vars(solver),recurse=mod.recurse,outside=mod.outside),
        'convert_gates',solver.convert_gates.__defaults__)
def word(solver,v):
    ans=v.copy();errs=[];stats=Counter()
    for start in range(0,len(v),2048):
        d,p=v[start:start+2048,:36].T.astype(np.int32),v[start:start+2048,36:].T.astype(np.int32)
        f,why,k=solver.A.s3_diagnose_and_convert(d,p,True)
        stats.update(why);errs.extend((start+i,why[i]) for i in np.flatnonzero(f))
        ans[start:start+len(f),36:]=k.T
    return ans,errs,dict(stats)
def quick_regression(op,solver):
    x,_,raw,oracle,lab=additional(True,False)
    v,_=padded(x,A.build_padding_family());k,err,h=word(solver,v)
    assert not err
    n=len(x);s=g.ExactGateSim(pack(v.T),n,24,852)
    before=s.v.copy();w=[list(range(12*i,12*(i+1))) for i in range(71)]
    f=op(s,w)
    compare(s,w,k)
    a=s.t_count();m=s.next_mid;ops=s.ops.copy();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=op(s,w,True)
    rec=ag.measurement(s,before,phase,ops,m,n,a,s.t_count()-a,after)
    assert a==43240 and s.t_count()==92402 and pending==2052
    print('VERIFIED optimized converter on all 11 witnesses',n,rec['sign_lane_pairs'],flush=True)
    return rec
def main():
    q='--fast' in sys.argv
    a,solver=permutation()
    op=joined(solver)
    short=quick_regression(op,solver)
    if q:return
    v=integrated(False,True,876,kernel=op,folded=Mixed,make_input=mixed,gain=gains(),
        word_oracle=lambda x:word(solver,x))
    prev=load(ROOT/'receipts'/'joint4.json')['VERIFIED']
    for key in ('opening','scan','source_sha','reference_tape_sha','raw_sha','pair_sha','padded_sha','scan_sha'):
        assert v[key]==prev[key],key
    assert prev['total_T']-v['total_T']==2446 and v['total_T']==211421
    finish('linked4',dict(physical=v,order=list(solver.D),additional=short),
           scope='Reordered optimized S3 within complete mixed-input phase plus independent converter probes. Missing 31 q digits and odd-jump circuits.')
if __name__=='__main__':main()
