# SPDX-License-Identifier: Apache-2.0
"""Conditional residual update. This DOES NOT synthesize the missing two-word exchange."""
from pathlib import Path
import json, os, time, runpy, hashlib, ctypes, math
from collections import Counter
assert __debug__ and os.environ.get('CUDA_VISIBLE_DEVICES')==''
root=Path(__file__).resolve().parents[1]
scan=runpy.run_path(str(root/'chair'/'scan.py'))
np=scan['np']; ps=scan['ps']; bits=scan['bits']
sc=runpy.run_path(str(root/'chair'/'scale.py'))
packing=runpy.run_path(str(root/'chair'/'pack.py'))
mul=sc['multiply'];lg=sc['lg'];pows=sc['pows']
def divide(a,b):
    assert b
    return mul(a,sc['x'][-int(lg[b])%4095])
def rank42():
    # F = GF(8)[a], a=2 has relative degree 4. Evaluate cubics at seven points.
    B=[1,sc['x'][585],sc['x'][1170]]
    def combine(i,base):
        z=0
        for j,c in enumerate(base):
            if (i>>j)&1:z^=c
        return z
    sub=[combine(j,B) for j in range(8)]
    assert len(set(sub))==8 and all(mul(x,y) in sub for x in sub for y in sub)
    basis=[mul(1<<j,b) for j in range(4) for b in B]
    to={combine(j,basis):j for j in range(4096)}
    assert len(to)==4096
    terms=[]
    for z in sub[1:]:
        factor=1
        for y in sub[1:]:
            if y!=z:factor=mul(factor,divide(2^y,z^y))
        forms=[0,0,0]
        for j in range(12):
            code=to[1<<j]
            y=0
            for b in reversed(range(4)):y=mul(y,z)^sub[(code>>(3*b))&7]
            for t in range(3):
                if (sub.index(y)>>t)&1:forms[t]|=1<<j
        # Three diagonal products and three pair products in the binary basis of GF(8).
        diagonal=[mul(b,b) for b in B]
        for i in range(3):
            for j in range(i):
                w=mul(B[i],B[j])
                diagonal[i]^=w
                diagonal[j]^=w
                terms.append((forms[i]^forms[j],mul(factor,w)))
        terms.extend((forms[j],mul(factor,diagonal[j])) for j in range(3))
    assert len(terms)==42 and all(a and b for a,b in terms)
    for i in range(12):
        for j in range(12):
            c=0
            for form,dest in terms:
                if ((form>>i)&(form>>j)&1):c^=dest
            assert c==mul(1<<i,1<<j)
    return terms
def indices(mask):
    return [i for i in range(12) if (mask>>i)&1]
def dot(w,bits):
    z=0
    for i in bits:z^=w[i]
    return z
def verify_lowering(terms):
    # Simulate the CX/CCX schedule without fusion, including a dirty output word.
    one=(1<<4096)-1
    A=[int.from_bytes(hashlib.shake_256(bytes([i])).digest(512),'little') for i in range(36)]
    before=A[:]
    cx=0
    for form,dest in terms:
        a=indices(form);b=[i+12 for i in a];c=[i+24 for i in indices(dest)]
        # Fan out the target pivot, accumulate parity into each control, then undo.
        ops=[(k,w[0]) for w in (a,b) for k in w[1:]]+[(c[0],k) for k in c[1:]]
        for x,y in ops:A[y]^=A[x]
        A[c[0]]^=A[a[0]]&A[b[0]]
        for x,y in reversed(ops):A[y]^=A[x]
        cx+=2*len(ops)
    assert A[:24]==before[:24]
    for lane in range(one.bit_length()):
        def word(V,offset):
            return sum(((V[offset+i]>>lane)&1)<<i for i in range(12))
        assert word(A,24)==word(before,24)^mul(word(A,0),word(A,12))
    return cx
def oracles(x,e):
    # Numeric x is a field element. Sorted zeros are on the left.
    # Return all S and the successive top two words for a supplied-pair test fixture.
    n=len(x)
    s=np.zeros((n,70),dtype=np.uint16)
    top=np.zeros_like(s)
    rows=np.arange(1,71,dtype=np.int32)
    for i in reversed(range(35)):
        idx=1+(lg[x[:,i],None]*rows+lg[e[:,i],None])%4095
        idx[x[:,i]==0,:]=0
        s^=pows[idx]
        j=2*(34-i)
        top[:,j:j+2]=s[:,j:j+2]
    return s,top
def join(dst,rows,shift):
    for i,col in enumerate(rows.T):
        for b,v in enumerate(bits(col)):dst[i][b]|=v<<shift
def fixture():
    dll=ctypes.CDLL(str(root/"tmp"/"reference.dll"))
    array=np.ctypeslib.ndpointer(dtype=np.uint16,flags="C_CONTIGUOUS")
    dll.from_moments.argtypes=[ctypes.c_int,array,array,array]
    dll.from_moments.restype=None
    rng=np.random.default_rng(scan['SEED'])
    prior=json.loads((root/'receipts'/'scan.json').read_text(encoding="utf-8"))["VERIFIED"]
    p=scan['weights']()
    values=[[[0]*12 for _ in range(num)] for num in (35,35,70,70)]
    markers=[0]*66
    n=0
    for batch,record in enumerate(prior['cohorts']):
        size=record['n']
        k=np.array(list(range(36))+[35]*4) if record['directed'] else rng.choice(36,size=size,p=p)
        j,e=scan['sample'](rng,k)
        if record['directed']:
            j[-4:]=np.array([np.arange(1,36),np.arange(4061,4096),np.arange(35)*117+1,np.arange(110,145)])
            e[-4:]=np.array([np.full(35,1),np.full(35,4095),1<<(np.arange(35)%12),np.arange(1,36)])
        assert record['support_and_values_sha256']==hashlib.sha256(j.tobytes()+e.tobytes()).hexdigest()
        # Advance the mask generator. All gate values here are independent of the masks.
        for _ in range(4095):rng.integers(0,4096,size,dtype=np.uint16)
        x=pows[j]
        ix=np.argsort(x,axis=1)
        x=np.take_along_axis(x,ix,axis=1);e=np.take_along_axis(e,ix,axis=1)
        g=np.where(x==0,0,pows[1+(lg[x]+lg[e])%4095]).astype(np.uint16)
        s,top=oracles(x,e)
        assert np.array_equal(s[:,0],np.bitwise_xor.reduce(g,axis=1))
        # Recover x,g from S alone in an independent classical reference. Only
        # after decoding compare with the true support and true nonzero labels.
        dx=np.empty_like(x,order="C"); dg=np.empty_like(g,order="C")
        dll.from_moments(size,s,dx,dg)
        assert np.array_equal(dx,x) and np.array_equal(dg,g)
        x,g=dx,dg
        print("VERIFIED reference from S",batch,size,ps.memory_info().peak_wset,flush=True)
        M=np.zeros((size,66),dtype=np.uint8)
        M[np.arange(size)[:,None],(x>>7)+np.arange(35)]=1
        for h,col in enumerate(M.T):markers[h]|=scan['pack'](col)<<n
        for dest,obj in zip(values,(x,g,s,top)):join(dest,obj,n)
        n+=size
        assert ps.memory_info().peak_wset<300000000
    return n,values,markers
def main():
    start=time.monotonic()
    terms=rank42()
    cx=verify_lowering(terms)
    forms=[(indices(a),indices(b)) for a,b in terms]
    n,(X,G,S,top),markers=fixture()
    assert n==102440
    print("VERIFIED field tensors and packed support fixture",n,ps.memory_info().peak_wset,flush=True)
    pack=packing["check"](n,[x[7:] for x in X],markers)
    print("VERIFIED packing",pack,flush=True)
    reg=[w[:] for w in S]
    exchange=runpy.run_path(str(root/"chair"/"last.py"))["exchange"]
    calls=Counter()
    def subtract(i,tag):
        # CNOT changes of coordinates have been fused algebraically for this bit-plane pass.
        # Each term is also verified in the physical, in-place basis above.
        m=2*(34-i)
        if not m:return
        a=[(dot(X[i],f),f,dst) for f,dst in forms]
        def update(j):
            left=reg[j-1];out=reg[j]
            for coeff,f,d in a:
                v=coeff&dot(left,f)
                for b in d:out[b]^=v
            calls[tag]+=1
        for j in range(m-1,0,-1):update(j)
        for b in range(12):reg[0][b]^=G[i][b]
        for j in range(1,m):update(j)
    # The exchange is an explicit oracle boundary. It is not a gate or free operation.
    for i in range(35):
        j=2*(34-i)
        assert reg[j:j+2]==top[j:j+2]
        if i==34:
            last,fwd=exchange(reg[0],reg[1],terms,mul)
            assert last==X[i] and reg[0]==G[i]
            reg[:2]=[last,reg[0]]
        else:reg[j:j+2]=[X[i][:],G[i][:]]
        subtract(i,"forward")
    assert all(reg[2*(34-i):2*(35-i)]==[X[i],G[i]] for i in range(35))
    for i in reversed(range(35)):
        j=2*(34-i)
        subtract(i,"reverse")
        assert reg[j:j+2]==[X[i],G[i]]
        if i==34:
            last,ret=exchange(reg[1],reg[0],terms,mul,True)
            reg[:2]=[reg[1],last]
            assert reg[:2]==top[:2]
        else:reg[j:j+2]=[v[:] for v in top[j:j+2]]
    assert reg==S and calls["forward"]==calls["reverse"]==2312
    scanrec=json.loads((root/'receipts'/'scan_field.json').read_text(encoding="utf-8"))["VERIFIED"]
    assert scanrec["cohorts"]==json.loads((root/"receipts"/"scan.json").read_text(encoding="utf-8"))["VERIFIED"]["cohorts"]
    total=fwd["ops"]["CCX"]+ret["ops"]["CCX"]+42*sum(calls.values())+pack["roundtrip_T"]+scanrec["ledger"]["T"]
    cost=math.log(2)/-math.log(.5+2*math.sqrt(-math.expm1(-128*math.log(2)/102400)))
    v=dict(scope="Residual updates, packing, last exchange, field phase. The other 34 exchanges in each direction were supplied by a classical reference and the test fixture.",
        last_exchange=dict(forward=fwd,reverse=ret,unpaid_HMR=0,errors=0),
        weighted=102400,directed=40,same_support_as_scan=True,reference_from_syndrome_errors=0,reference_is_classical=True,field_basis_checks=144,unfused_mul_dirty_output_trials=4096,
        terms=terms,per_mul12={"CCX":42,"CX":cx,"extra_Q":0},fixed_shear_Q=840,per_direction_mul12=dict(calls),
        shear_per_direction=dict(CCX=42*2312,CX=cx*2312+12*34,HMR=0),packing=pack,restoration_errors=0,
        unpaid_packer_HMR=0,all_top_word_errors=0,phase_component=scanrec["ledger"]["T"],conditional_components_T=total,
        local_peak_Q_without_missing_exchanges=max(fwd["peak_Q"],ret["peak_Q"],840,pack["peak_local_Q"],scanrec["ledger"]["peak_local_Q"]),
        peak_RSS_bytes=ps.memory_info().peak_wset,seconds=round(time.monotonic()-start,3))
    assert v["peak_RSS_bytes"]<400000000 and total==220377
    budgets={q:290e9/cost/q**2-total for q in (877,880,889)}
    out={"VERIFIED":v,"PROJECTED":{"combined_exchanges_T_exclusive":budgets,"achieved":False,"global_Q":None,"total_T":None}}
    (root/'receipts'/'shear.json').write_text(json.dumps(out,indent=2)+'\n',encoding="utf-8")
    print(json.dumps({k:x for k,x in v.items() if k!='terms'},indent=2))
    print("PROJECTED",budgets)
if __name__=="__main__":main()


