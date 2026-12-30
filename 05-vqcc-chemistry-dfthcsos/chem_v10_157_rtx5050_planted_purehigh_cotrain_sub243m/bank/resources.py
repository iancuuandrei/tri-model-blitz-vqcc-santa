# SPDX-License-Identifier: Apache-2.0
"""Exact SpinFreeData_V1 costs, column information, and separate modeled loader totals."""
import csv, math, json, hashlib, sys
from readback import np, dm, HERE, OFFICIAL, digest
from dfthcsos.scoreinfra import costs_prepare as cp

COST_PIN="7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da"
VERIFY_PIN="0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d"
assert digest(cp.__file__)==COST_PIN and digest(OFFICIAL/"verify.py")==VERIFY_PIN

def generic(A,m):
    """Opus #3, src/pareto.py:48-51. Generic width m, including final padding."""
    n=math.ceil(math.log2(A))
    b=2*n+m
    return (math.sqrt(b*b+4*max(0.,(A-n-1)*m))-b)/2

def costs(shape,lam):
    r,b,c=shape
    A=76+r*b
    model=cp.SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    o,i=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
    outer,inner,givens=map(int,(model.outer_state_prep(), model.inner_state_prep(),model.givens_rotations()))
    sel=math.ceil(math.log2(A))
    non_loader=outer+inner+givens
    persistent=int(o["persistent"]+i["persistent"])
    temp=max(int(o["temporary"]),int(i["temporary"]))
    values=[]
    for J in range(5,11):
        extra=128-sel-J*7
        assert 0<=extra<=temp
        Q=persistent+J*7+max(temp,extra)
        batches=math.ceil(75/J)
        count=batches*generic(A,7*J)
        v=dict(J=J,loaders=batches,padding=batches*J-75,addresses=A,selection_qubits=sel,
            state_prep_persistent=persistent,state_prep_temporary=temp,state_prep_Q=persistent+temp,
            angle_register_qubits=J*7,Q=Q,T_outer=outer,T_inner=inner,T_givens=givens,
            T_without_loaders=non_loader,lambda_eff=lam,model_generic_ccx_per_pass=count)
        for label,eta in (("48",1.49),("neon",1.20)):
            v["model_"+label+"_ccx_per_pass"]=eta*count
            v["model_"+label+"_score"]=lam*Q*(non_loader+2*eta*count)
        for target in (230,265,312.4):
            stop=(target*1e6/(lam*Q)-non_loader)/2
            v["ccx_per_pass_strict_sub_"+str(target)+"M"]=math.ceil(stop)-1
        values.append(v)
    return dict(model_sha256=COST_PIN,verify_sha256=VERIFY_PIN,outer=o,inner=i,by_J=values)

def rank(vectors):
    basis={}
    for v in vectors:
        while v:
            k=v.bit_length()
            if k not in basis:
                basis[k]=v
                break
            v^=basis[k]
    return len(basis)

def entropy(count):
    p=count[count>0]/count.sum()
    return float(-np.sum(p*np.log2(p)))

def analyze(q):
    assert q.shape[1]==75 and np.array_equal(q>>6,(q>>5)&1)
    bits=(q[:,:,None]>>np.arange(7,dtype=np.uint8))&1
    n=len(q)
    flat=bits.reshape(n,-1)
    live=flat.sum(0)
    nonconstant=int(((live>0)&(live<n)).sum())
    words=[]
    columns=[]
    for j in range(75):
        c=np.bincount(q[:,j],minlength=128)
        words.append(dict(angle=j,entropy_bits=entropy(c),distinct=int((c>0).sum()),zero=int(c[0]),
                          histogram={str(k):int(c[k]) for k in np.flatnonzero(c)}))
        for bit in range(7):
            ones=int(bits[:,j,bit].sum())
            columns.append(dict(angle=j,bit=bit,ones=ones,zeros=n-ones,entropy_bits=entropy(np.array([ones,n-ones]))))
    # Quotient out the constant vector. Also compute the rank after
    # removing all affine selections because the compiler can use CNOTs.
    v=[int.from_bytes(c.tobytes(),"little") for c in np.packbits(flat,axis=0,bitorder="little").T]
    const=(1<<n)-1
    normalized=[x if x&1==0 else x^const for x in v]
    sel=math.ceil(math.log2(n))
    free=[const]+[int.from_bytes(np.packbits((np.arange(n)>>k)&1,bitorder="little").tobytes(),"little") for k in range(sel)]
    rank_free=rank(free)
    per_group={}
    for j in range(5,11):
        per_group[str(j)]=[rank(free+v[k:k+7*j])-rank_free for k in range(0,len(v),j*7)]
    summary=dict(rows=n,physical_output_bits=len(v),nonconstant_bits=nonconstant,
          identical_top_bit_pairs=int(np.all((q>>6)==((q>>5)&1),axis=0).sum()),
          unique_nonconstant_columns_up_to_complement=len(set(normalized)-{0}),
          column_rank_modulo_constants=rank(normalized),active_bits_modulo_affine=rank(free+v)-rank_free,
          active_by_loader_modulo_affine=per_group,
          sum_word_entropy_bits_per_row=sum(x["entropy_bits"] for x in words),
          sum_physical_bit_entropy_per_row=sum(x["entropy_bits"] for x in columns),
          sum_six_bit_entropy_per_row=sum(x["entropy_bits"] for x in columns if x["bit"]!=6),
          ones_by_bit=bits.sum((0,1)).tolist(),zero_words=int((q==0).sum()),
          bottom_k_zeros={str(k):int((q%(1<<k)==0).sum()) for k in range(1,7)})
    return dict(summary=summary,word_columns=words,bit_columns=columns)

def csv_file(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8",newline="") as out:
        wr=csv.DictWriter(out,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def test():
    for shape in ((11,127,37),(24,63,27),(22,63,33),(10,127,41)):
        v=costs(shape,46.87)["by_J"]
        a,b=v[0],v[-1]
        print(shape,a["Q"],b["Q"],a["T_without_loaders"],a["model_neon_score"]/1e6,b["model_neon_score"]/1e6)
        if shape==(24,63,27):
            assert (a["Q"],b["Q"],a["T_without_loaders"])==(390,425,5779)
            assert abs(b["model_neon_score"]/1e6-225.8)<.06
        if shape==(11,127,37):
            assert (a["Q"],b["Q"],a["T_without_loaders"])==(405,440,6439)
    q=np.random.default_rng(885).integers(-32,32,size=(1473,75))
    s=analyze((q%128).astype("u1"))["summary"]
    assert s["active_bits_modulo_affine"]==450
    print("Resource and GF(2) tests PASS")

if __name__=="__main__":
    test()
