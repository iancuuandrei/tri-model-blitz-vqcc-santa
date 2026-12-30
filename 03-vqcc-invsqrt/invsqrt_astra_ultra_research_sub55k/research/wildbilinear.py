# SPDX-License-Identifier: Apache-2.0
"""A real conditional parity-compressed cleanup and a restricted support test
on all actual cubic repairs in the linked key11 stream."""
from common import *
from time_span import pack,sample
from itertools import combinations
import kickmix as km
def operation(n,share):
    gate=[f'APPEND_TO_REGISTER q{i} r0' for i in range(22)]+['REGISTER r0 "x"']
    gate+=['CCX q0 q1 q22']
    for i in range(n):
        gate +=[f'CCX q22 q{2+i} q{23+i}',f'CX q{2+i+n} q{23+i}']
    gate+=['HMR q22 b0','CZ q0 q1 if b0']
    for i in range(n):
        gate+=[f'HMR q{23+i} b{i+1}',f'Z q{2+i+n} if b{i+1}']
    for i in reversed(range(n)):
        if share:
            part=[f'CX q{2+j} q{2+i} if b{j+1}' for j in range(i)]
            gate+=[f'PUSH_CONDITION if b{i+1}']+part+[f'CCZ q0 q1 q{2+i}']+part[::-1]+['POP_CONDITION']
            gate+=[f'BIT_STORE0 b{j+1} if b{i+1}'for j in range(i)]
        else:
            gate+=[f'CCZ q0 q1 q{2+i} if b{i+1}']
    return '\n'.join(gate)+'\n'
def bench(n,share):
    v=official()
    lines=operation(n,share)
    c=km.Circuit(lines)
    f=io.BytesIO();c.to_file(f,format='kmb');kmb=f.getvalue()
    rt=km.Circuit.from_file(io.BytesIO(kmb),format='kmb')
    assert c==rt
    qubits,anc=v.validate_registers(rt,v.ProblemSpecInvSqrt.for_n_p(10))
    hits=0;bad=dirty=altered=0
    for x in chunks(16384):
        s=km.Simulator(batch_size=len(x),seed=783+int(x[0]),counting_operations=True,debug_print=False)
        b=v.to_bits(x.astype(U),22);s.clear_for_shot();s.write_across_shots(qubits,b);s.do(rt)
        altered+=int(np.sum((s.read_across_shots(qubits)!=b).any(axis=0)))
        dirty+=int(np.sum(s.read_across_shots(anc).any(axis=0)))
        p=np.fromiter((v.half_turns_to_units(s.read_shot_phase(i)) for i in range(len(x))),U,len(x))
        bad+=int(np.sum(p!=0));hits+=int(s.operation_statistics().num_toffoli_like)
    expected=1-2**(-n) if share else n/2
    assert altered+dirty+bad==0 and abs(hits/N-(1+n+expected))<.003
    return dict(block='standalone identity with a cubic term per erased target',r=n,collapsed=share,N=N,phase_errors=bad,dirty=dirty,
                input_errors=altered,total_products=hits,products=hits/N,expected_cleanup=expected,observed_cleanup=hits/N-n-1,
                roundtrip=True,sha256=digest(kmb),ops=len(rt),Q=rt.num_qubits)
def support():
    path=BASE/'work/key11/output/invsqrt.kmx'
    lines=path.read_text().splitlines();P=[]
    for i,line in enumerate(lines):
        t=line.split();p=t[0]
        q=[int(v[1:]) for v in t if v.startswith('q')]
        b=int(t[-1][1:])if 'if' in t else None
        h=int(t[2][1:])if p=='HMR' else int(t[1][1:])if p in ('BIT_STORE0','BIT_INVERT')else None
        P.append((p,b,h,q))
    # All formulae for the first register are simulated on the same x.
    x=sample(4608);M=(1<<len(x))-1
    V=[pack(x>>j&1)for j in range(22)]+[0]*14
    def trial(active,tally=False):
        a=V[:];B=[0]*4096;st=[];S={}
        for i,(p,b,h,q) in enumerate(P):
            if p=='PUSH_CONDITION':
                st.append(B[b]);continue
            if p=='POP_CONDITION':st.pop();continue
            if (b is not None and not B[b])or (st and not all(st)):continue
            if p=='HMR':a[q[0]]=0;B[h]=int(h in active)
            elif p=='BIT_STORE0':B[h]=0
            elif p=='BIT_INVERT':B[h]^=1
            elif p=='X':a[q[0]]^=M
            elif p=='CX':a[q[1]]^=a[q[0]]
            elif p=='CCX':a[q[2]]^=a[q[0]]&a[q[1]]
            elif p=='SWAP':a[q[0]],a[q[1]]=a[q[1]],a[q[0]]
            elif p=='CSWAP':
                u=a[q[0]]&(a[q[1]]^a[q[2]])
                a[q[1]]^=u;a[q[2]]^=u
            elif p=='CCZ':
                m=[a[z]for z in q]
                v=[u if not u&1 else M^u for u in m]
                span={0}
                for u in v:span|={t^u for t in span}
                S[i]=span
        assert a==V
        return S
    pre={} ;counts={}
    flags=[h for p,b,h,q in P if p=='HMR']
    for j in range(96):
        active=set(map(int,np.array(flags)[np.random.default_rng(9987+j).integers(0,2,len(flags)).astype(bool)]))
        sites=trial(active)
        for k,r in sites.items():counts[k]=counts.get(k,0)+1
        for a,b in combinations(sorted(sites),2):
            s=len(sites[a]&sites[b])
            if s>=4:pre.setdefault((a,b),[0,0])[0]+=1
            if s>=4:pre[(a,b)][1]=max(pre[(a,b)][1],s)
    print('cubic support',len(counts),'of',sum(p=='CCZ'for p,*_ in P),'pairs',pre,flush=True)
    return dict(circuit=sha(path),x_sha=digest(x.tobytes()),n=len(x),transcripts=96,sites=len(counts),paired=[[i,j,*v]for (i,j),v in pre.items()],
       scope='Only the common-factor test for current affine CCZ controls modulo constants on prescribed assignments, without changing intermediate states.')
def run():
    data=support();tot=[]
    for share in (False,True):
        a=bench(5,share);print(a,flush=True);tot.append(a)
    write('wildbilinear',dict(control_projection=data,experiment=tot))
if __name__=='__main__':run()
