# SPDX-License-Identifier: Apache-2.0
"""Independent regression at all eight previously failing supports. The
circuit receives four raw jets and 31 already converted digits, exactly
the R14 interface. All public bit masks, signs and the inverse are tested.
"""
from pathlib import Path
import sys,importlib.util
ROOT15=Path(__file__).resolve().parents[1]
R14=ROOT15.parent/'free_width_arch_14'
sys.path.insert(0,str(R14/'chair'))
from joint_four import *
from exceptional import detect,lift
from odd import reverse_order
from functools import cache
from collections import Counter

def finish15(tag,v,p=None):
    if '--fast' in sys.argv:return
    q=ROOT15/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=v,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,
        missing=p or ['31 later digits from the raw jet','coherent jump handling','global accounting and qualification']))
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)

def load_neon():
    path=ROOT12/'neon_regular'/'check.py'
    tag=read(ROOT12/'COUNCIL.json')['neon_regular']
    assert digest(path)==tag['script_sha256']=='6f7f7f21c38b9f5aad888b4d26ce2e7010586b59cd48587363ea3cecf3ff6fc7'
    assert digest(path.with_name('receipt.json'))==tag['receipt_sha256']
    spec=importlib.util.spec_from_file_location('dqi_role_switch',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
nr=load_neon()

def examples():
    docs=[read(ROOT12/'receipts'/(k+'.json'))['VERIFIED'] for k in ('exceptional','second_support')]
    rows=[docs[0]['directed']['chosen_place']]
    for group in docs:rows.extend(group['support_holdout']['examples'])
    bad=read(ROOT12/'receipts'/'negative.json')['VERIFIED']['cases']
    assert len(rows)==len(bad)==8
    for v,z in zip(rows,bad):
        assert v['first_nonunit_m']==z['m'] and len(v['roots'])==z['weight']
        assert z['unclean_control']==1 and z['paid_signs']==33
    return rows

def payload_at_roots(xs,ee,d):
    # Direct Lagrange numerator at the padded denominator. Every K(x)
    # equals q(x)^35*x*e(x). At other points the selector must be zero.
    w,n=ee.shape
    p=blank(35,n)
    for i,x in enumerate(xs):
        roots=np.delete(xs,i)
        qx=lift(roots[:,None])[1:,0]
        t=mul(mul(x,factor(int(x))),ee[i])
        p^=mul(qx[:,None],t)
    return mul(p,d[-1])

def word_oracle(d,p,where):
    x=ref.sqrt_table[d];a,b=x[::2],x[1::2]
    z=ref.sqrt_table[p];t=mul(z[-1],I[b[-1]]);z[-1]=t
    z[:34:2]^=mul(t,b[:-1])
    payload=np.vstack((z[:34:2],z[1:34:2]))
    aa,bb,y,st,hist=mp.solve(a,b,payload)
    eq(aa,a);eq(bb,b);eq(st,first(d)//2)
    assert all(record[2][0]==where for record in hist)
    L=blank(35,len(t));L[:34:2]=y[:17];L[1:34:2]=y[17:];L[-1]=t
    K=dw.apply(d,L)
    pp,ll=reverse_raw(d,K);eq(pp,p);eq(ll,L)
    aa,bb,x0,st1,hist1=mp.solve(a,b,y,True)
    eq(aa,a);eq(bb,b);eq(st1,st);eq(x0,payload)
    return K,np.vstack((x,z)),np.vstack((x,L))

def construct(short=False):
    data=[];spec=[];labels={};inputs=[];targets=[];offset=0
    for k,row in enumerate(examples()):
        x=np.array(row['roots'],np.int32)
        m=row['first_nonunit_m'];w=len(x);n=1 if short else 1+12*w
        # The old regression used coefficients 1..w of the partial fraction,
        # i.e. x*amplitude. Vary one nonzero amplitude at a time in a full
        # GF(2) basis while preserving the original support.
        base=mul(np.arange(1,w+1,dtype=np.int32),I[x])
        e=np.repeat(base[:,None],n,axis=1)
        if not short:
            directions=np.array([3]+[1<<i for i in range(1,12)],np.int32)
            for i in range(w):
                e[i,1+12*i:13+12*i]^=mul(base[i],directions)
        assert e.all()
        xx=np.tile(x[:,None],(1,n))
        raw=moments(xx,e)
        tape,ok=extraction(raw)
        assert ok.all(),(k,int((~ok).sum()))
        d,p=synth_word(tape)
        eq(d,mul(lift(xx),d[-1]))
        eq(p,payload_at_roots(x,e,d))
        eq(detect(d),np.full(n,m,np.int32))
        K,src,tgt=word_oracle(d,p,m)
        for i,r in enumerate(x):
            z=np.zeros(n,np.int32)
            for c in K[::-1]:z=mul(z,r)^c
            eq(z,mul(mul(factor(int(r)),r),e[i]))
            labels.setdefault(int(r),[]).append(((np.arange(offset,offset+n,dtype=np.uint32)<<12)|e[i].astype(np.uint32)))
        mixed=tape.copy();mixed[:8]=br.change(br.basis('input',70)[:8],raw)
        data.append(np.vstack((mixed,d,K)).T.astype(np.uint16))
        inputs.append(src.T.astype(np.uint16));targets.append(tgt.T.astype(np.uint16))
        spec.append(dict(case=k,weight=w,m=m,rows=n,offset=offset,raw_sha=sha(raw.T.astype(np.uint16))))
        offset+=n
    size=max(sum(map(len,v)) for v in labels.values())
    cells=np.zeros((4096,size),np.uint32);count=np.zeros(4096,np.int32)
    source=hashlib.sha256()
    for x in range(1,4096):
        if x in labels:
            z=np.concatenate(labels[x]);assert (np.diff(z.astype(np.int64)>>12)>0).all()
            count[x]=len(z);cells[x,:len(z)]=z
        source.update(int(count[x]).to_bytes(4,'little'));source.update(cells[x,:count[x]].tobytes())
    return np.vstack(data),(cells,count,offset,source.hexdigest()),spec,np.vstack(inputs),np.vstack(targets)

def joint(solver,cap,quick):
    data,oracle,cases,x,y=construct(quick)
    print('PORT',len(data),[z['m'] for z in cases],int(oracle[1].sum()),flush=True)
    ans=program(data[:,:70],data[:,70:],oracle,int(oracle[1].sum()),True,source=combined,
                sink=back,solver=solver,scanner=dense_twisted,cap=cap)
    assert ans['rows']==len(data) and ans['nonzero_points']==4095
    assert ans['failed_payload_coefficients']==ans['failed_selectors']==0
    assert ans['failed_values']==ans['failed_phases']==ans['unclean_scratch']==0
    return dict(cases=cases,physical=ans,core_input_sha=sha(x),core_output_sha=sha(y),
                scope='One constructed and seven sampled failing supports. One original residue vector and 12*w independent changes at each support. Four raw jets plus 31 supplied later digits.')
def main():
    check7();quick='--fast' in sys.argv
    res=joint(nr.solve_gates_ext,939,quick)
    ans=res['physical']
    assert ans['parts']['common']==93090 and ans['parts']['undo_common']==91746
    assert ans['total_T']==322251 and ans['peak_Q']==939
    if not quick:assert ans['rows']==2768
    finish15('regression',res)
if __name__=='__main__':main()
