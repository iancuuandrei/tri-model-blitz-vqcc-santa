"""Independent byte-level, all-address, all-measurement transition proof.
No compiler module and no gate list is imported. Requires python without -O.
"""
import numpy as np
from pathlib import Path
import struct,hashlib,json,sys,zipfile,io,itertools
from collections import Counter
if not __debug__:raise RuntimeError('Assertions required')
def parse(data):
    assert data[:16].hex()=='d750c7d5c329d326e3cc9f6834f2b8bf'
    version,nq,nb,nreg,nop,n3,n2,n1,nbit,ncond,s,t,u=struct.unpack_from('<4I9Q',data,16)
    assert (version,nreg,s,t,u)==(2,6,0,0,0) and 46<=nq<=128 and nb==nbit and nb<699050
    pos=104
    def read(kind):
        nonlocal pos
        ty,n=struct.unpack_from('<QQ',data,pos)
        assert ty==kind
        pos+=16+n;assert pos<=len(data)
        return memoryview(data)[pos-n:pos]
    for j in range(6):
        part=read(0)
        l,n=struct.unpack_from('<II',part)
        name='selection' if not j else 'word_'+str(j-1)
        assert bytes(part[8:l+8]).decode()==name
        reg=range(11) if not j else range(4+7*j,11+7*j)
        assert n==len(reg) and list(part[8+l:].cast('I'))==[2**31+x for x in reg]
    codes=read(1)
    stream=[read(j).cast("I") for j in range(2,10)]
    assert [len(x) for x in stream]==[n3,n3,n3,n2,n2,n1,nbit,ncond] and nop==len(codes)
    assert not len(read(10)) and bytes(read(11))==bytes(8) and pos==len(data)
    streams=list(map(iter,stream))
    def take(*ids):return tuple(next(streams[i]) for i in ids)
    ops=[]
    for op in codes:
        if op==49:a=take(0,1,2)
        elif op==33:a=take(3,4)
        elif op==17:a=take(5)
        elif op==80:a=take(5,6)
        elif op==128:a=take(7)
        elif op==144:a=take(5,7)
        elif op==160:a=take(3,4,7)
        else:raise ValueError(f'Unsupported instruction {op}')
        ops.append((op,*a))
    assert all(next(s,None) is None for s in streams)
    return nq,nb,ops
def pack(x):return int.from_bytes(np.packbits(x,bitorder="little"),"little")
def endpoints(q,k):
    n=len(q)
    address=[pack(np.arange(n*2)%n>>i&1) for i in range(11)]
    after=q[:,k*5:k*5+5];before=q[:,(k-1)*5:k*5] if k else np.zeros_like(after)
    def word(b,c):
        return [pack(np.concatenate([x,y])>>i&1) for x,y in zip(b.T,c.T) for i in range(7)]
    return address+word(before,after),address+word(after,before),2*n
def check(nq,nb,ops,expected,stats=False):
    a,b,M=expected
    q=a+[0]*(nq-46)
    phase={};one=(1<<M)-1;wc=0;direct=0
    for op in ops:
        c=op[0]
        if c==33:
            _,i,j=op
            assert 0<=i<nq and 0<=j<nq and i!=j
            q[j]^=q[i];wc+=11<=i<46
        elif c==49:
            _,i,j,w=op
            assert len({i,j,w})==3 and min(i,j,w)>=0 and max(i,j,w)<nq
            q[w]^=q[i]&q[j];direct+=int(11<=i<46 or 11<=j<46)
        elif c==17:
            assert 0<=op[1]<nq
            q[op[1]]^=one
        elif c==80:
            _,j,r=op
            assert 0<=j<nq and r==len(phase) and r<nb
            phase[r]=q[j];q[j]=0
        else:
            assert c in (128,144,160)
            r=op[-1];assert r in phase
            if c==128:phase[r]^=one
            elif c==144:
                assert 0<=op[1]<nq
                phase[r]^=q[op[1]]
            else:
                _,i,j,_=op
                assert 0<=i<nq and 0<=j<nq and i!=j
                phase[r]^=q[i]&q[j]
    assert q[:11]==b[:11],'selection'
    assert q[11:46]==b[11:],'word'
    assert not any(q[46:]),'workspace'
    assert len(phase)==nb and not any(phase.values()),'phase'
    if stats:
        return dict(width=nq,hmr=nb,ccx=sum(op[0]==49 for op in ops),ops=len(ops),
           word_cx=wc,word_ccx=direct,checked_transitions=M,phase_nonzero=0,z_pow=0)
def negatives(nq,nb,ops,expected):
    # Fixed mutations selected without sampling the outcomes. Each trial mutates
    # a new copy of the parsed instruction list.
    last=len(ops)
    m0=next(i for i,v in enumerate(ops) if v[0]==80)
    prod=next(i for i,v in enumerate(ops) if v[0]==49)
    mutations={'selection_flip':(last,(17,2)),'word_flip':(last,(17,11)),
        'dirty_scratch':(last,(17,nq-1)),'CZ_unrepaired':(last,(160,0,2,0)),
        'Z_unrepaired':(last,(144,1,0)),'NEG_unrepaired':(last,(128,0)),
        'bad_width':(last,(17,128)),'unsupported':(last,(192,1)),
        'wrong_outcome':(m0,(80,ops[m0][1],nb)),
        'CCX_alias':(prod,(49,1,2,1)),'erase_random_word':(last,(80,11,0)),
        'drop_measurement':(m0,None)}
    # The first and last three nonlinear data writes are selected by syntax,
    # before running any mutation. A missing write changes the transposition.
    writes=[i for i,v in enumerate(ops) if v[0]==49 and 11<=v[-1]<46 and (v[-1]-11)%7<6]
    for j in (0,1,2,-3,-2,-1):
        mutations['delete_write_'+str(j)]=(writes[j],None)
    phase=[i for i,v in enumerate(ops) if v[0]==160 and max(v[1:3])<11]
    for j in (0,-1):mutations['delete_CZ_'+str(j)]=(phase[j],None)
    result={}
    for name,(i,v) in mutations.items():
        bad=ops.copy()
        if i==last:bad.append(v)
        elif v is None:del bad[i]
        else:bad[i]=v
        try:check(nq,nb,bad,expected)
        except AssertionError:result[name]='rejected'
        else:raise RuntimeError(name)
    return result
def reconstruct(q,edges):
    v=np.zeros((len(q),76));v[:,0]=1
    visited={0}
    for t,(a,b) in enumerate(edges):
        assert a in visited and b not in visited;visited.add(b)
        theta=np.pi*(q[:,t]/64)
        v[:,b]=v[:,a]*np.sin(theta);v[:,a]*=np.cos(theta)
    return v
def audit(archive,source,negative=True):
    with zipfile.ZipFile(archive) as z, np.load(source,allow_pickle=False) as t:
        assert sorted(z.namelist())==sorted(['submission.npz']+[f'angle_k_{i}.kmb' for i in range(15)])
        with np.load(io.BytesIO(z.read('submission.npz')),allow_pickle=False) as sub:
            q=sub['angle_words'];e=sub['tree_edges']
            assert q.shape==t['angle_words'].shape and np.max(q)<128
            for key in ('U','W','H2_I','H1_I','Hsym_lower'):assert np.array_equal(t[key],sub[key])
            base=reconstruct(t['angle_words'],t['tree_edges']);actual=reconstruct(q,e)
            err=float(np.max(np.abs(base-actual)))
            err_u=float(np.max(np.abs(actual[76:]-sub['U'].reshape(-1,76))))
            assert err<1e-14 and err_u<1e-14
            order=[next(j for j,p in enumerate(t['tree_edges']) if tuple(p)==tuple(x)) for x in e]
            diff=int(np.count_nonzero(t['angle_words'][:,order]!=q))
            rec=[]
            for k in range(15):
                raw=z.read(f'angle_k_{k}.kmb')
                parsed=parse(raw);end=endpoints(q,k)
                line=check(*parsed,end,True)
                if negative:line['negative']=negatives(*parsed,end)
                line.update(k=k,sha256=hashlib.sha256(raw).hexdigest());rec.append(line)
    return dict(raw_to_submitted_word_differences=diff,rotation_order=order,
       signed_decode_max_delta=err,max_du=err_u,checked_transitions=sum(r['checked_transitions'] for r in rec),
       rejected=sum(len(r.get('negative',[])) for r in rec),ccx=sum(r['ccx'] for r in rec),
       width=max(r['width'] for r in rec),hmr=sum(r['hmr'] for r in rec),ops=sum(r['ops'] for r in rec),loaders=rec)
if __name__=='__main__':
    r=audit(*sys.argv[1:3])
    print(json.dumps(r,indent=2))
