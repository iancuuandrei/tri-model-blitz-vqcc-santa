#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent full-domain proof check with the archived integer-bitset simulator.
Requires Python and NumPy. Neither HiGHS nor qhdl is imported.
"""
from generator import ROOT,PORTABLE,PORTABLE_SHA,sha,check
import hashlib,json,tarfile,types
import numpy as np
Q=1<<64
D=1<<61
N=3133452
def archived_simulator():
    check(sha(PORTABLE)==PORTABLE_SHA,'portable source drift')
    with tarfile.open(PORTABLE) as ar:
        member=next(m for m in ar.getmembers() if m.name.endswith('/public_generator/invsqrt/tools/invsqrt_lib.py'))
        src=ar.extractfile(member).read()
    check(hashlib.sha256(src).hexdigest()=='989f725067b4e78989f855b2b9eecb0ab9b372964aa31390c6174488cdc0f60d','reference module drift')
    lib=types.ModuleType('invsqrt_lib')
    lib.__file__=member.name
    exec(compile(src,member.name,'exec'),lib.__dict__)
    return lib
def dual(rows,r,e,t,u,bias):
    valid=set()
    for rec in rows:
        j,g=rec['column'],rec['fixed_units']
        acc=[0]*33
        num=den=const=0
        for x,s,w in rec['terms']:
            check(type(x)==int and 1<=x<=N and type(w)==int and w>0 and s in (1,-1),'invalid witness')
            vec=[int(a[x-1]) for a in r]
            y=int(e[x-1])+(vec[j]*(g-u[j]) if j is not None else 0)
            num+=w*(int(t[x-1])-s*y)
            const+=s*w
            den+=w
            for k,v in enumerate(vec):acc[k]+=s*w*v
        check(all(v==0 for k,v in enumerate(acc) if k!=j) and (not bias or not const),'dual cancellation')
        check(den>0 and (num,den,num//den)==(rec['numerator'],rec['denominator'],rec['upper_floor']),'wrong rational bound')
        if j is not None:
            check(num<0,'restricted angle bound must be negative')
            valid.add((j,g))
    check(valid=={(k,v) for k in range(33) for v in (0,D)},'incomplete bracket proofs')
def main():
    lib=archived_simulator()
    xs=np.arange(1,N+1,dtype=np.uint64)
    tgt,t=lib.reference(xs)
    t=t.astype(np.int64)
    def run(p):
        hdr,ops=lib.parse_kmx(p)
        check(hdr==[f'APPEND_TO_REGISTER q{i} r0' for i in range(22)]+['REGISTER r0 "x"'],'wrong x register')
        sim=lib.Sim(xs,nq=39,hmr='zero')
        sim.run(ops)
        check(np.array_equal(xs,sim.value(range(22))) and not any(sim.q[22:]),'wrong quantum result')
        e=(sim.phase_units()-tgt).view(np.int64)
        check(np.all(np.abs(e).view(np.uint64)<=t.astype(np.uint64)),'phase tolerance failure')
        fine=[(lib.half_turns_to_units(a),lib.unpack(v,N)) for _,_,a,v in sim.rot if lib.half_turns_to_units(a)%D]
        check(len(fine)==33,'unexpected fine count')
        return [v for v,r in fine],[r for v,r in fine],e,int((t-np.abs(e)).min())
    control=ROOT/'output/invsqrt.kmx'
    candidate=ROOT/'best/output/invsqrt.kmx'
    u,m,e,base=run(control)
    v,n,f,margin=run(candidate)
    check(all(0<w<D for w in u),'grid endpoints')
    check(all(np.all(a!=b) for a,b in zip(m,n)),'different observables')
    offset=(D+sum(v))%Q
    residual=e+offset
    for a,b,r in zip(u,v,m):
        shift=(-b-a+Q//2)%Q-Q//2
        residual+=np.int64(shift)*r
    check(np.array_equal(residual,f),'incorrect global offset or rotation map')
    info=dict(domain=N,control_sha=sha(control),candidate_sha=sha(candidate),control_margin=base,margin=margin,
              phase_offset=offset,complemented=33,checks={})
    for bias,wrap,angle in [(False,'unwrap.json','angle_certificate.json'),(True,'unwrap_bias.json','bias_certificate.json')]:
        case=json.loads((ROOT/'analysis'/wrap).read_text())
        d=json.loads((ROOT/'analysis'/angle).read_text())
        check(case['circuit']==d['circuit']==sha(control),'witness drift')
        jxs=case['observations']
        check(all(type(x)==int and 1<=x<=N for x in jxs),'invalid minor rows')
        W=case['inverse']
        B=m+([np.ones(N,np.uint8)] if bias else [])
        size=len(B)
        check(len(jxs)==len(W)==size and len(set(jxs))==size,'bad basis size')
        width=0
        for i,row in enumerate(W):
            check(len(row)==size and all(type(k)==int for k in row),'non-integer minor')
            for j,col in enumerate(B):
                check(sum(k*int(col[x-1]) for k,x in zip(row,jxs))==int(i==j),'no left inverse')
            width+=sum(abs(k)*(abs(int(e[x-1]))+int(t[x-1])) for k,x in zip(row,jxs))
        check(width+2*int(t.max())<D//2,'cannot rule out wrapping')
        check(d['full']['column'] is None,'free LP missing')
        dual([d['full']]+d['restricted'],m,e,t,u,bias)
        check(d['full']['upper_floor']==(margin if bias else base),'integer gap')
        info['checks'][angle]=dict(integer_upper=d['full']['upper_floor'],witnesses=len(d['restricted'])+1,
            rotation_removals_excluded=33,wrap_bound=width+2*int(t.max()),half_T_grid=D//2)
    print(json.dumps(info,indent=2))
    (ROOT/'analysis/independent_proof.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
