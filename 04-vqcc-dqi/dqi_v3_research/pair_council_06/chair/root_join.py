# SPDX-License-Identifier: Apache-2.0
"""A joined first cut. No CPU selectors or degrees. R5 serialization as an independent test."""
from fixtures import HOME,R5,load,save,sys,sha,C,np,psutil,pack,inputs,directed
from network import bridge,proof,switches
from collections import Counter
import runpy,time,json,gc
import native
SPLIT=HOME/"astra_split"
sys.path.insert(0,str(SPLIT))
from split import Split
edge=runpy.run_path(str(SPLIT/'check.py'))['boundaries']
def bits(a):
    rows=np.packbits(a,axis=0,bitorder="little").T.copy()
    return [int.from_bytes(b,'little') for b in rows]
def codewords(packet):
    n=len(packet)
    result=[]
    for j in range(107):
        result.extend(bits(np.unpackbits(packet[:,j:j+1],axis=1,bitorder='little')))
    assert not any(result[851:]) and len(result)==856
    return result[:851]
def flatten(w):return [z for v in w for z in v]
def main():
    fast="--fast" in sys.argv
    start=time.monotonic()
    data=np.vstack([directed() if fast else inputs(),edge()])
    n=len(data)
    dll=C.CDLL(str(HOME/'tmp'/'root_ref.dll'))
    dll.start_root.argtypes=[C.c_int]+[C.c_void_p]*5
    parent=np.empty_like(data);packet=np.empty((n,107),np.uint8)
    K=np.empty(n,np.uint8);value=np.empty((n,2),np.uint16)
    assert not dll.start_root(n,*(v.ctypes.data for v in [data,parent,packet,K,value]))
    assert np.array_equal(K,np.count_nonzero(data[:,:35]>=2048,axis=1))
    hist=np.bincount(K,minlength=36)
    assert np.min(hist)>0
    ref=json.loads((SPLIT/'receipt.json').read_text(encoding="utf-8-sig"))["split"]
    if not fast:
        assert sha(data)==ref['pairs'] and sha(parent)==ref['parent'] and sha(K)==ref['degrees']
        old=load(R5/'receipts'/'linked_H.json')
        assert sha(parent[:102440,:35])==old['numerator_sha256'] and sha(parent[:102440,35:])==old['locator_sha256']
    info=dict(sha_parent=sha(parent),sha_pairs=sha(data),sha_packet=sha(packet),sha_degrees=sha(K),
        eval_sha256=sha(value),n_by_right_degree=hist.tolist())
    inp=pack(parent);target=flatten(pack(value));kt=bits(np.unpackbits(K[:,None],axis=1,bitorder='little')[:,:6])
    wanted=codewords(packet)+[0]*25
    del data,parent,K,packet,value
    p=proof()
    down,up=bridge(),bridge(True)
    read,clear=native.read(1,0,False),native.read(1,0,True)
    divide,multiply=native.divide(False),native.divide(True)
    info.update(dict(network=p,network_switches=len(switches()),dynamic_switches=sum(any(z) for i,j,z in switches())))
    w=Split(inp,n)
    assert w.z==list(range(840,846)) and flatten(w.a+w.d)==list(range(840))
    def core(back):
        w.stages=[];w.o=Counter();w.peak=846
        for i in (reversed(range(35)) if back else range(35)):
            w.stage(i,back)
            if not (i%7):print("VERIFIED root row",i,back,round(time.monotonic()-start,1),flush=True)
        b=w.bill()
        refbill=ref["inverse" if back else "forward"]
        assert b['T']==refbill['T']-refbill['breakdown']['route']['T']
        assert b['HMR']==refbill['HMR']-refbill['breakdown']['route']['HMR']
        assert b['peak_Q']==876 and b['unpaid']==0
        return b
    fw=core(False)
    assert w.read(w.z)==kt
    raw=w.v.copy();rec=down.run(raw,n)
    assert rec==wanted
    y=read.run(divide.run(rec,n),n)
    assert y[851:875]==target and y[875]==0
    z=multiply.run(clear.run(y,n),n);assert z==rec
    w.v=up.run(z,n)
    assert w.v==raw and w.read(w.z)==kt
    del raw,rec,y,z,wanted
    gc.collect()
    bw=core(True)
    assert not any(w.v[840:]) and w.words_out()==inp
    for direction,bill,op,probe,query in [('down',fw,down,divide,read),('up',bw,up,multiply,clear)]:
        ar=op.stats();dv=probe.stats();rq=query.stats()
        both=ar['T']+bill['T']
        info[direction]=dict(polynomial_core=bill,routing_and_header=ar,optional_division=dv,optional_read=rq,
            T_to_boundary=both,T_with_read=both+dv['T']+rq['T'],Q=max(bill['peak_Q'],ar['Q'],dv['Q'],rq['Q']),
            HMR_to_boundary=bill['HMR']+ar['ops']['HMR'],HMR_with_read=bill['HMR']+ar['ops']['HMR']+dv['ops']['HMR']+rq['ops']['HMR'])
        print("VERIFIED",direction,n,both,info[direction]['T_with_read'],flush=True)
    if fast:return
    info.update(dict(scope="One full reversible root split to the exact 851-bit R5 packet. Optional reads of both V(1) and R(1). No H or later cuts.",
        weighted=102400,directed=n-102400,errors=0,unpaid_HMR=0,restoration_errors=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
    save("root_join.json",info)
if __name__=="__main__":main()
