# SPDX-License-Identifier: Apache-2.0
"""Astra H for the unweighted numerator. Word program, no bit-level T or global score claim."""
from numerator import home
from q2chain import read,inputs,directed,sha,call,np
import ctypes as C,time,json,psutil,runpy,sys
Lower=runpy.run_path(str(home/'astra_link'/'bridge.py'))['Lower']
def forward(S):
    h=Lower(S.T)
    h.walk()
    assert h.peak==36 and sum(h.t.values())==3215440
    return np.stack(h.w[::2][::-1]+h.w[1::2][::-1],axis=1)
def backward(data):
    h=Lower([data[:,j] for i in range(34,-1,-1) for j in (i,35+i)])
    h.walk(True)
    assert h.peak==36 and sum(h.t.values())==3215440
    return np.stack(h.w,axis=1)
def main():
    fast="--fast" in sys.argv
    start=time.monotonic()
    fields=C.CDLL(str(home/'tmp'/'numerator.dll'))
    I=C.c_int;P=C.c_void_p
    fields.startS.argtypes=[I,P,P]
    fields.checkND.argtypes=[I,I,P,P]
    data=directed() if fast else inputs()[:102440].copy()
    n=len(data);S=np.empty_like(data)
    call(fields.startS,n,data,S)
    state=forward(S)
    print("VERIFIED H forward",n,round(time.monotonic()-start,2),flush=True)
    call(fields.checkND,n,35,data,state)
    restored=backward(state)
    assert np.array_equal(restored,S)
    print("VERIFIED H return",n,round(time.monotonic()-start,2),flush=True)
    if fast:return
    q=read(home/'receipts'/'compatible_chain.json')
    assert sha(data)==q['pair_sha256'] and sha(S)==q['initial_sha256']
    assert sha(state[:,:35])==q['numerator_sha256'] and sha(state[:,35:])==q['locator_sha256']
    rec=dict(VERIFIED=dict(scope="Astra H word-level with padding, affine wire permutations, both directions, no HMR. No binary gate replay of H.",
        weighted=102400,directed=40,pair_sha256=sha(data),initial_sha256=sha(S),numerator_sha256=sha(state[:,:35]),
        locator_sha256=sha(state[:,35:]),value_errors=0,restoration_errors=0,peak_RSS_bytes=psutil.Process().memory_info().peak_wset),
        PROJECTED=dict(peak_Q=876,T_forward=3215440,T_inverse=3215440,build=False))
    (home/'receipts/linked_H.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
