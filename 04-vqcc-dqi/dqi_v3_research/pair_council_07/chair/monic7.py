# SPDX-License-Identifier: Apache-2.0
"""Replay the lower projected Neon splitting tree. Full forward and independent inverse are tested
on field words, and both intermediate and output byte strings are checked against gate tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'neon_h'))
from block_h import BlockH, SPLIT_MONIC,_v_horner_merge_prefix
import common as cur
from common import np,hashlib,time
def main():
    fast='--fast' in sys.argv
    ndh=hashlib.sha256();cfh=hashlib.sha256()
    if fast:
        x=cur.inp(True)
        s=np.empty_like(x);cur.call(cur.dll("pencil").startS,x,s)
        ref=np.empty_like(x)
        cur.call(cur.dll("project_unit").reference,x,ref,np.empty_like(x),np.zeros(16,np.int64))
    else:
        s=np.load(cur.HOME/'tmp'/'moments.npy',mmap_mode='r')
        assert cur.sha(s)==cur.load(cur.HOME/'receipts'/'pencil.json')['sha_input']
        x=cur.inp(False)
        ref=np.empty_like(x)
        cur.call(cur.dll("project_unit").reference,x,ref,np.empty_like(x),np.zeros(16,np.int64))
        del x
        assert cur.sha(ref)==cur.load(cur.HOME/'receipts'/'unit.json')['sha_input']
    t=time.monotonic()
    for pos in range(0,len(s),16384):
        sl=slice(pos,pos+16384)
        v=s[sl];n=len(v);lim=np.full(n,35,dtype=np.int32);on=np.ones(n,dtype=bool)
        prog=BlockH([w.copy() for w in v.T],split_table=SPLIT_MONIC)
        prog.series(list(range(70)),lim,on,rev=False)
        cf=np.stack(prog.w[::2]+prog.w[1::2],axis=1)
        if pos<102440:cfh.update(cf[:102440-pos].tobytes())
        _v_horner_merge_prefix(prog.w[::2],prog.w[1::2],lim,on,rev=False)
        result=np.stack(prog.w[::2][::-1]+prog.w[1::2][::-1],axis=1)
        assert np.array_equal(result,ref[sl]),pos
        if pos<102440:ndh.update(result[:102440-pos].tobytes())
        del prog,cf
        # Construct a new solver from the reference ND tensor alone, with fresh storage.
        fresh=[ref[sl,j].copy() for i in reversed(range(35)) for j in (i,i+35)]
        inv=BlockH(fresh,split_table=SPLIT_MONIC)
        inv.walk(rev=True)
        assert np.array_equal(np.stack(inv.w,axis=1),v),pos
        del inv,fresh
        print("VERIFIED monic split",pos+n,round(time.monotonic()-t,1),flush=True)
    if fast:return
    gate=cur.load(cur.HOME/'receipts'/'combined.json')
    word=cur.load(cur.HOME/'neon_h'/'receipt.json')['common_cohort']
    assert ndh.hexdigest()==gate['nd_common_sha'] and cfh.hexdigest()==word['cf_sha256']
    assert cur.sha(s[:102440])==gate['sha_moments']==word['initial_sha256']
    cur.write("monic7",dict(VERIFIED=dict(scope="SPLIT_MONIC on all lanes, word level only. CF bytes agree with the other splitting tree on the common cohort. ND bytes agree with the gate program.",
        weighted=102400,directed=len(s)-102400,root_cut=SPLIT_MONIC[35],split_table=SPLIT_MONIC,
        sha_input=cur.sha(s),sha_output=cur.sha(ref),sha_common_nd=ndh.hexdigest(),sha_common_cf=cfh.hexdigest(),
        value_errors=0,restoration_errors=0,peak_RSS_bytes=cur.peak()),PROJECTED=dict(full_gate_T=None,full_Q=None,build=False)))
if __name__=="__main__":main()
