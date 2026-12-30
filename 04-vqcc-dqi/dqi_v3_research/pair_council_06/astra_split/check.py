# SPDX-License-Identifier: Apache-2.0
"""Guarded deterministic test of one complete 35-slot split. No submission formats."""
from pathlib import Path
import numpy as np
import hashlib, json, time, psutil
from split import (Split,R,TOP,BASE,HERE,inputs,sha,pack,tower,terms,exp,fft,bits,mul,
                   linear_probe,undo_basis,charge,line_plan,label_step)
from dual import directed
E=np.tile(exp[1:],2)
LOG=np.zeros(4096,dtype=np.uint16)
LOG[exp[1:]]=np.arange(4095,dtype=np.uint16)
def gf(a,b):
    return E[LOG[a]+LOG[b]]*((a!=0)&(b!=0))
def reference(data):
    """Independent product over dual numbers, including a zero for every padded slot.
    Keep the higher numeric half in a separate product for the expected answer.
    """
    s=len(data)
    def create():
        d=np.zeros((s,R+1),np.uint16)
        d[:,0]=1
        return d,np.zeros_like(d)
    d,a=create()
    l,u=create()
    r,v=create()
    n=np.zeros(s,dtype=np.int64)
    def extend(d,a,j,x,g,mask=None):
        h=d[:,:j+2]; p=a[:,:j+2]
        new_a=gf(x,p)^gf(g,h)
        new_d=gf(x,h)
        new_a[:,1:]^=p[:,:-1]
        new_d[:,1:]^=h[:,:-1]
        if mask is None:
            p[:]=new_a;h[:]=new_d
        else:
            np.copyto(p,new_a,where=mask)
            np.copyto(h,new_d,where=mask)
    for j in range(R):
        x,g=data[:,j:j+1],data[:,R+j:R+j+1]
        extend(d,a,j,x,g)
        right=x>=TOP
        n+=right[:,0]
        extend(l,u,j,x,g,~right)
        extend(r,v,j,x,g,right)
    assert (d[:,R]==1).all()
    m=R-n
    ix=np.arange(s)
    assert (r[ix,n]==1).all() and (l[ix,m]==1).all()
    def concat(a,b):
        out=a[:,:R].copy()
        for i in np.unique(m):
            where=m==i
            out[where,i:]=b[where,:R-i]
        return out
    return np.hstack((a[:,:R],d[:,:R])), np.hstack((concat(u,v),concat(l,r))), n

def bitcols(z):
    return [int.from_bytes(np.packbits((z>>j)&1,bitorder="little"),"little") for j in range(6)]
def schedules(s):
    return {str(k):sum(d['T'] for d in s if d['i']==k) for k in range(36)}
def trial(data):
    start=time.monotonic()
    s=len(data)
    p=np.empty_like(data)
    y=np.empty_like(data)
    n=np.empty(s,dtype=np.int64)
    for begin in range(0,s,2048):
        sl=slice(begin,begin+2048)
        p[sl],y[sl],n[sl]=reference(data[sl])
    print("reference complete",len(data),round(time.monotonic()-start,3),flush=True)
    init=pack(p)
    w=Split(init,len(data))
    def audit(w,i,back):
        before=i if back else i+1
        if not i%7:print('step',i,'back',back, round(time.monotonic()-start,3),'peak',psutil.Process().memory_info().peak_wset,flush=True)
        got=w.read(w.z)
        expect=n if before%2 else np.minimum(n,before)
        assert got==bitcols(expect), (i,back,got,bitcols(expect))
    fw,sf=w.execute(False,audit)
    assert w.read(w.z)==bitcols(n)
    assert w.words_out()==pack(y)
    print("Forward",fw, round(time.monotonic()-start,3),flush=True)
    bw,sb=w.execute(True,audit)
    assert not any(w.read(w.z)) and w.words_out()==init
    assert schedules(sf)==schedules(sb) and fw==bw
    print("Backward",bw, round(time.monotonic()-start,3),flush=True)
    return dict(lanes=len(data),forward=fw,inverse=bw,forward_steps=sf,reverse_steps=sb,
        pairs=sha(data),parent=sha(p),children=sha(y),degrees=sha(n.astype(np.uint8)),
        degree_histogram=np.bincount(n,minlength=36).tolist(),errors=0)


def validate_linear():
    # 36 words including the leading constant. Independent indeterminates for every bit.
    d=[[1<<(12*j+i) for i in range(12)] for j in range(R+1)]
    f=[w.copy() for w in d]
    for j in reversed(range(R+1)):
        col=fft.N[j]
        for i,k in fft.mat_diag(fft.fpow(col[j],4094)): f[j][k]^=f[j][i]
        for i,c in enumerate(col[:-1]):
            if c:f[i]=fft.scaled_add(f[i],f[j],c)
    frozen=[w.copy() for w in f]
    count=0
    for asc in (False,True):
        num=0
        for t,out in linear_probe(f,asc):
            assert t==(TOP+num if asc else 4095-num)
            z=1
            for j in range(R+1):
                M=fft.linear_rows(z)
                assert all(((out[i]>>(12*j))&4095)==M[i] for i in range(12))
                z=mul(z,t)
            num+=1
        assert num==TOP and frozen==f and undo_basis(f)==d
        count+=num
    return dict(labels_both_orders=count,binary_columns=count*36*12)

def validate_ranks():
    cases=[]
    for b,free in [(6,17)]+[(k,17-k) for k in range(1,7)]:
        plan,hmr,used=line_plan(b,free)
        lanes=1<<(13+b)
        one=(1<<lanes)-1
        vec=[one//((1<<(1<<k))+1) for k in range(13+b)]
        hit=one//((1<<8192)-1)
        for dec in (False,True):
            v=vec[:13]+[c^(one if dec else 0) for c in vec[13:]]+[0]*used
            target=vec[1:13]
            label_step(plan,v,target,tuple(range(11)))
            assert v[:13]==vec[:13] and not any(v[13+b:])
            carry=hit
            for j in range(13,13+b):
                assert (v[j]^(one if dec else 0))==vec[j]^carry
                carry&=(one^vec[j] if dec else vec[j])
            assert target==[k^carry for k in vec[1:13]]
        cases.append(dict(b=b,free=free,used=used,states_per_direction=lanes,
                          T_per_label=hmr+1,HMR_per_label=hmr))
    return cases

def validate_field():
    for a in range(12):
        for b in range(12):
            z=0
            for f,m in terms:
                if ((f>>a)&(f>>b))&1:z^=m
            assert z==mul(1<<a,1<<b)
    assert len(set(int(v) for v in exp))==4096
    assert all(int(exp[j])==mul(2,int(exp[j-1])) for j in range(2,4096))
    return dict(bilinear_columns=144,tower_cases=4096,tower_charges=tower.verify())

def boundaries():
    # Every K, both endpoint labels, repeated zeros or no padding and constant residues.
    out=[]
    for n in range(36):
        m=35-n
        for a,b in [(list(range(1,m+1)),list(range(2048,2048+n))),
                    ([0]*m,list(range(4096-n,4096)))]:
            p=a+b
            out.append(p+[int(v!=0) for v in p])
    return np.array(out,dtype=np.uint16)

def independent_cost(s):
    # Independent charge formulas, one row per public step.
    def ge(t):
        val=0
        while 0<t<64:
            u=t&-t
            val+=6-u.bit_length()
            t+=u
        return val
    def add(t):return sum(max(0,4-j) for j in range(6) if (t>>j)&1)
    for d in s:
        i=d['i']
        if d['part']=='arithmetic':
            u=R-1-i
            m=max(0,u-1)+max(0,i-1)
            want=(2*(R-1)+2*m)*42+198*((i>0)+(u>0))+12
        if d['part']=='left':
            want=2*ge(i+(i&1))
            want+=18 if i==34 else (TOP*18+2*add(i+1)+(i&1)*5)
        if d['part']=='right':
            b=i.bit_length()
            want=2*ge(i+1)+(TOP*(12+b+max(0,2*b-6)) if i else 12)
        if d['part']=='route':
            want=sum(10+24*(j//2) for j in range(2,36))
        assert want==d['T'],(d,want)

def source_hashes():
    files=[HERE/'split.py',HERE/'check.py',HERE.parent/'guard.py',HERE.parent/'limit.py',
           BASE/'pair_council_03/chair/dual.py',BASE/'pair_council_03/chair/information.py',
           BASE/'pair_council_05/astra_selector/check.py']
    files+=[BASE/'pair_council_02/chair'/f for f in ('check.py','two.py','boolean.py','retain.py')]
    files+=[BASE/'clean_sheet_290/receipts'/f for f in ('scan_field.json','shear.json')]
    files.append(BASE/'pair_council_02/RESULTS.json')
    return {f.relative_to(BASE).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}

def main():
    start=time.monotonic()
    evidence=dict(field=validate_field(),ranks=validate_ranks(),linear=validate_linear())
    raw=inputs()
    assert raw.shape==(102554,70)
    assert sha(raw[:102440])=='2e53884691117029329a84b7117068e43311840ba445466137b46a9b2bc8e51c'
    extra=boundaries()
    data=np.vstack((raw,extra))
    cohorts={}
    for name,l,h in (('w_k_squared',0,102400),('common_directed',102400,102440),
                     ('additional_directed',102440,102554),('boundary',102554,len(data))):
        x=data[l:h,:35]
        cohorts[name]=dict(lanes=h-l,sha256=sha(data[l:h]),
            right_degrees=np.bincount((x>=TOP).sum(axis=1),minlength=36).tolist(),
            padding=int((x[:,0]==0).sum()))
    del raw
    print('field, linear, counters and fixtures checked',round(time.monotonic()-start,3),flush=True)
    t=trial(data)
    for s in ('forward_steps','reverse_steps'):independent_cost(t[s])
    assert min(t["degree_histogram"])>=2
    t['weighted_phase_coefficients_both_directions']=2*102400*t['forward']['HMR']
    report=dict(SPDX_License_Identifier="Apache-2.0",status="VERIFIED local MSB root split and inverse only",
        excluded=["H","other tree cuts","frontier code","packing","phase of the competition","score"],
        sources_sha256=source_hashes(),cohorts=cohorts,common_102440_sha256=sha(data[:102440]),
        foundations=evidence,split=t,peak_RSS_before_write=psutil.Process().memory_info().peak_wset,
        seconds_before_write=round(time.monotonic()-start,3))
    (HERE/'receipt.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print("VERIFIED",report['peak_RSS_before_write'],report['seconds_before_write'],flush=True)
if __name__=="__main__":main()
