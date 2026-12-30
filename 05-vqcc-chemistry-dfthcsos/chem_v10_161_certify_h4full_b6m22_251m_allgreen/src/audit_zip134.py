# SPDX-License-Identifier: Apache-2.0
# Modified for Astra #161. See NOTICE.
# Modified for Astra 148. See NOTICE.
# Modified for Astra 134. See NOTICE.
"""Astra 100 (adapted from Astra 97) adaptation of Astra 89 for the unchanged lower arrays. Independent raw Kickmix v2 ZIP and state audit, standard library only.
Packet layout follows the Neon 77 audit. Proof, NPY reader and negative tests
are independent of the emitter, NumPy, native code and the Google verifier.
"""
from pathlib import Path
import ast,ctypes as ct,hashlib,io,json,math,os,random,struct,sys,zipfile
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import limit
limit.check()

if not __debug__ or sys.byteorder!="little":
    raise RuntimeError("Run without -O on a little-endian host")
os.environ["CUDA_VISIBLE_DEVICES"]=""
for env in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env]="1"
if os.name=="nt":
    assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4<<20),ct.c_size_t(218000000),4)
    affinity=ct.c_size_t()
    assert ct.windll.kernel32.GetProcessAffinityMask(ct.c_void_p(-1),ct.byref(affinity),ct.byref(ct.c_size_t()))
    mask=0x1400 if affinity.value&0x1400==0x1400 else affinity.value&-affinity.value
    assert ct.windll.kernel32.SetProcessAffinityMask(ct.c_void_p(-1),ct.c_size_t(mask))

def peak():
    if os.name!="nt":return None
    data=ct.create_string_buffer(80)
    assert ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),data,80)
    value=struct.unpack_from("<Q",data,8)[0]
    assert 0<value<=240000000
    return value

A=1473
FULL=(1<<(2*A))-1
PINS=("dcfa45a87a79ca0185a8310ead8ab13131b24bfa879b6fb61cf1f45c01d035a5",
      "1a7a55b038a8e1379b74b44de64dc1606d19a9a7df4c6580adea602f0c8089bc")
MAGIC=bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
SCHEMA={"U":("<f8",(11,127,76)), "W":("<f8",(11,127,35)), "H1_I":("<f8",()),
        "H2_I":("<f8",(11,35)), "Hsym_lower":("<f8",(2926,)), "tree_edges":("<i8",(75,2)),
        "angle_words":("|u1",(A,75)), "brot":("<i8",())}
# Each operand stream is consumed exactly once, in opcode order.
OP={17:("X",5),33:("CX",3,4),49:("CCX",0,1,2),80:("HMR",5,6),
    128:("NEG",7),144:("Z",5,7),160:("CZ",3,4,7)}
def h(data):return hashlib.sha256(data).hexdigest()

def array_payload(raw,key):
    assert raw[:8]==b"\x93NUMPY\x01\x00"
    pos=10+struct.unpack_from("<H",raw,8)[0]
    header=ast.literal_eval(raw[10:pos].decode("ascii"))
    typ,shape=SCHEMA[key]
    assert header==dict(descr=typ,shape=shape,fortran_order=False)
    assert len(raw)-pos==math.prod(shape)*int(typ[-1])
    return raw[pos:]

def parse(raw):
    assert raw[:16]==MAGIC
    ver,nq,nb,nreg,nop,n3,n2,n1,nbit,ncond,na,nt,nchar=struct.unpack_from("<4I9Q",raw,16)
    assert (ver,nreg,na,nt,nchar)==(2,6,0,0,0)
    assert 46<=nq<=128 and 0<nb==nbit and max(nq,nb)-1<699050
    pos=104
    def read_packet(expected):
        nonlocal pos
        kind,size=struct.unpack_from("<2Q",raw,pos)
        assert kind==expected and pos+16+size<=len(raw)
        pos+=16+size
        return memoryview(raw)[pos-size:pos]
    regs=[("selection",0,11)]+[(f"word_{j}",11+7*j,7) for j in range(5)]
    for name,start,n in regs:
        header=struct.pack("<II",len(name),n)+name.encode("ascii")
        wires=struct.pack(f"<{n}I",*(0x80000000+i for i in range(start,start+n)))
        assert read_packet(0)==header+wires
    codes=read_packet(1)
    assert len(codes)==nop
    data=[read_packet(j).cast("I") for j in range(2,10)]
    assert [len(s) for s in data]==[n3,n3,n3,n2,n2,n1,nbit,ncond]
    assert not read_packet(10) and read_packet(11)==bytes(8) and pos==len(raw)
    assert max(max(s,default=0) for s in data[:6])==nq-1
    assert max(max(s,default=0) for s in data[6:])==nb-1
    it=[iter(s) for s in data]
    gates=[]
    for c in codes:
        assert c in OP, "unsupported opcode or rotation"
        op,*idx=OP[c]
        fields=tuple(next(it[i]) for i in idx)
        wires=fields[:-1] if idx[-1]>=6 else fields
        assert len(wires)==len(set(wires)) and all(w<nq for w in wires)
        if idx[-1]>=6:assert fields[-1]<nb
        gates.append((op,*fields))
    assert all(next(t,None) is None for t in it)
    return nq,nb,gates

def planes(words,k):
    if k<0:return [0]*35
    lanes=[]
    for j in range(5):
        column=words[k*5+j::75]
        for b in range(7):
            lanes.append(sum(((w>>b)&1)<<i for i,w in enumerate(column)))
    return lanes

def states(words,k,nq):
    # Low A lanes are forward inputs and high A lanes are reverse inputs.
    address=[sum(((a>>b)&1)<<a for a in range(A)) for b in range(11)]
    selection=[v|(v<<A) for v in address]
    x,y=planes(words,k-1),planes(words,k)
    def state(u,v):
        return selection+[i|(j<<A) for i,j in zip(u,v)]+[0]*(nq-46)
    return state(x,y),state(y,x)

def simulate(ops,init,goal,nb):
    s=init.copy()
    phase={}
    for op in ops:
        g,a=op[:2]
        if g=="CX":s[op[2]]^=s[a]
        elif g=="X":s[a]^=FULL
        elif g=="CCX":s[op[3]]^=s[a]&s[op[2]]
        elif g=="HMR":
            b=op[2]
            if a<46:return "public measurement"
            if b in phase or b>=nb:return "invalid measurement bit"
            phase[b]=s[a]
            s[a]=0
        elif g=="CZ":phase[op[3]]^=s[a]&s[op[2]]
        elif g=="Z":phase[op[2]]^=s[a]
        elif g=="NEG":phase[a]^=FULL
        else:return "illegal gate"
    assert len(phase)==nb
    bad={}
    for label,values in (("selection",[s[i]^goal[i] for i in range(11)]),
                         ("words",[s[i]^goal[i] for i in range(11,46)]),
                         ("scratch",s[46:]),("phase",phase.values())):
        mismatch=0
        for v in values:mismatch|=v
        if mismatch:
            bad[label]=[(mismatch & ((1<<A)-1)).bit_count(),(mismatch>>A).bit_count()]
    return bad

def negative(k,ops,init,goal,nb):
    rng=random.Random(8900+k)
    rejected=[]
    def test(name,mutant,idx=None):
        failure=simulate(mutant,init,goal,nb)
        assert failure, ("accepted mutation",k,name,idx)
        rejected.append(dict(mutation=name,index=idx,detected=failure))
    for gate,n in (("CCX",6),("CZ",5),("CX",4)):
        for i in rng.sample([i for i,op in enumerate(ops) if op[0]==gate],n):
            test("drop "+gate,ops[:i]+ops[i+1:],i)
    for name,op in [("rotation",("Z_POW",0,0.5)),("phase",("Z",0,0)),("scratch",("X",len(init)-1)),
                    ("selection",("X",0)),("measure public",("HMR",11,nb)),("reuse",("HMR",46,0))]:
        test(name,ops+[op])
    assert len(rejected)==21
    # Extra point faults at the sole incomplete bank. Uncompute the selector
    # and require the precise one-address syndrome in both directions.
    invert=[("X",i) for i in range(11) if not ((A-1)>>i)&1]
    stack=[("CCX",0,1,46)]+[("CCX",44+i,i,45+i) for i in range(2,11)]
    for gate,label in [(("CX",55,11),"words"),(("Z",55,0),"phase")]:
        failure=simulate(ops+invert+stack+[gate]+stack[::-1]+invert[::-1],init,goal,nb)
        assert failure=={label:[1,1]},failure
    return rejected

def main(file,original,receipt):
    raw=file.read_bytes()
    assert h(original.read_bytes())==PINS[0]
    names=[f"angle_k_{k}.kmb" for k in range(15)]
    sha=hashlib.sha256()
    rows=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted(names+["submission.npz","tree_edges.npy","LICENSE","NOTICE"])
        assert h(z.read("LICENSE"))=="cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
        assert b"Astra 100 (adapted from Astra 97)" in z.read("NOTICE") and b"Astra 89" in z.read("NOTICE") and b"V7-APEX" in z.read("NOTICE")
        member_sha={n:h(z.read(n)) for n in z.namelist()}
        sub=z.read("submission.npz")
        with zipfile.ZipFile(io.BytesIO(sub)) as npz,zipfile.ZipFile(original) as before:
            assert sorted(npz.namelist())==sorted(k+".npy" for k in SCHEMA)
            arrays={k:array_payload(npz.read(k+".npy"),k) for k in SCHEMA}
            assert z.read("tree_edges.npy")==npz.read("tree_edges.npy")
            assert sorted(npz.namelist())==sorted(before.namelist())
            npy_sha256={}
            for k in SCHEMA:
                npy_sha256[k+".npy"]=h(before.read(k+".npy"))
                assert npz.read(k+".npy")==before.read(k+".npy")
                assert arrays[k]==array_payload(before.read(k+".npy"),k)
            words=arrays["angle_words"]
            assert h(words)==PINS[1] and max(words)<128
            # Independently reconstruct the unchanged orbitals, including all
            # 76 one-body rows. Check both versions of U against their words.
            edges=list(struct.iter_unpack("<qq",arrays["tree_edges"]))
            assert len(edges)==75
            seen={0}
            for p,c in edges:
                assert p in seen and 0<=c<76 and c not in seen
                seen.add(c)
            original_words=array_payload(before.read("angle_words.npy"),"angle_words")
            input_u=array_payload(before.read("U.npy"),"U")
            def orbital(row):
                v=[1.0]+[0.0]*75
                for a,(p,c) in zip(row,edges):
                    x=math.pi*a/64
                    co,si=math.cos(x),math.sin(x)
                    v[p],v[c]=v[p]*co-v[c]*si,v[p]*si+v[c]*co
                return v
            err=udiff=0.0
            for i in range(A):
                sl=slice(75*i,75*i+75)
                u,v=orbital(original_words[sl]),orbital(words[sl])
                udiff=max(udiff,max(abs(a-b) for a,b in zip(u,v)))
                assert u==v and udiff==0.
                if i>=76:
                    for raw_u,vec in ((input_u,u),(arrays["U"],v)):
                        vals=struct.unpack_from("<76d",raw_u,8*76*(i-76))
                        assert all(math.isfinite(x) for x in vals)
                        err=max(err,max(abs(x-y) for x,y in zip(vec,vals)))
            assert err<1e-13
            assert struct.unpack("<q",arrays["brot"])==(7,)
            for k,n in enumerate(names):
                data=z.read(n)
                sha.update(data)
                nq,nb,ops=parse(data)
                counts=Counter(op[0] for op in ops)
                start,end=states(words,k,nq)
                assert simulate(ops,start,end,nb)=={}
                killed=negative(k,ops,start,end,nb)
                rows.append(dict(k=k,sha256=h(data),nq=nq,nb=nb,ccx=counts["CCX"],hmr=counts["HMR"],
                       gates=len(ops),counts=counts,max_wire_bit_id=max(nq,nb)-1,z_pow=0,forward=A,reverse=A,
                       scratch_leaks=0,phase_residuals=0,selection_errors=0,word_errors=0,
                       mutations_rejected=len(killed),details=killed,tail_faults_rejected=2))
                print(n,counts["CCX"],"bidirectional PASS",len(killed),flush=True)
            for k in ("U","W","H2_I","H1_I","Hsym_lower","tree_edges"):sha.update(npz.read(k+".npy"))
    total=lambda key:sum(r[key] for r in rows)
    assert total("ccx")==3587
    assert sha.hexdigest()=="c6c9733da6bf8deecf88255e97f916344713792db2ae56baa9c270425bf88f5a" and sub==original.read_bytes()
    assert total("hmr")>0 and total("gates")>0
    assert total("forward")==total("reverse")==22095 and total("tail_faults_rejected")==30
    assert total("mutations_rejected")==315 and total("forward")+total("reverse")==44190
    assert not any(m in sys.modules for m in ("numpy","kickmix","leader","kmb77","follower","table","dfthcsos"))
    result=dict(status="PASS",zip_sha256=h(raw),submission_npz_sha256=h(sub),submission_sha256=sha.hexdigest(),
        source_table_sha256=PINS[0],post_sign_sha256=h(words),dtypes={k:v[0] for k,v in SCHEMA.items()},
        member_sha256=member_sha,npy_payload_sha256=npy_sha256,max_U_difference=udiff,unchanged_npy_payloads=len(SCHEMA),max_scalar_trig_roundoff=err,stdlib_only=True,loaders_checked=len(rows),forward=total("forward"),reverse=total("reverse"),
        transitions_verified_exact=total("forward")+total("reverse"),total_z_pow=total("z_pow"),total_ccx=total("ccx"),
        total_hmr=total("hmr"),total_gates=total("gates"),scratch_leaks=total("scratch_leaks"),
        phase_residuals=total("phase_residuals"),word_errors=total("word_errors"),selection_errors=total("selection_errors"),
        max_qubits=max(r["nq"] for r in rows),max_wire_bit_id=max(r["max_wire_bit_id"] for r in rows),
        mutations_total=len(rows)*21,mutations_rejected=total("mutations_rejected"),extra_tail_faults_rejected=total("tail_faults_rejected"),
        peak_rss_bytes=peak(),pid=os.getpid(),per_loader=rows)
    receipt.write_text(json.dumps(result,indent=2)+"\n","utf8",newline="\n")
    print({k:v for k,v in result.items() if k not in ("per_loader","member_sha256")})

if __name__=="__main__":main(*map(Path,sys.argv[1:]))
