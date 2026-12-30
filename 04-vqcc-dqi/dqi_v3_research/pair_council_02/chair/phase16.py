# SPDX-License-Identifier: Apache-2.0
"""16-bin phase, adapted from the local Apache-2.0 Neon member's grouping.
Reuses one redundant marker and repays two deferred measurement signs per slot.
The classical transform is taken from the previous local round.
"""
import numpy as np
from collections import Counter
import gc,time,runpy,hashlib,json,sys,psutil
from check import exp,root,old,weights,prior
neon=runpy.run_path(str(root/'neon_order'/'check.py'))
scale=runpy.run_path(str(old.parent/'chair'/'scale.py'))
packer=neon["pack_bits_np"];plane=neon["int_to_bitplanes"]
class Signs(neon["StrictCircuit"]):
    def __init__(self,n,inputs):
        super().__init__(n,inputs)
        self.held={}
        self.delayed=0
        self.classical_extra=0
    def hold(self,w,key):
        assert key not in self.held and w in self.live
        self.held[key]=self.read(w)
        self.count['HMR']+=1
        self.wire[w]=0
        self.release(w)
        self.delayed+=1
        self.classical_extra=max(self.classical_extra,len(self.held))
    def settle(self,key,w1,w2):
        assert w1!=w2 and self.held.pop(key)==self.read(w1)&self.read(w2)
        self.count['CZ_IF_HMR']+=1
    def hmr(self,w,payer):
        self.classical_extra=max(self.classical_extra,len(self.held)+1)
        super().hmr(w,payer)
    def restore_marker(self,dst,src,val):
        # If the last pointer is not already on H[49]'s original wire, swap it back.
        if src!=dst:
            assert dst in self.pool and self.wire[dst]==0
            self.pool.remove(dst)
            self.live.add(dst)
            self.wire[dst],self.wire[src]=self.wire[src],self.wire[dst]
            self.count['SWAP']+=1
            self.release(src)
        assert self.read(dst)==val and not self.held
        self.init=(*self.init,dst)
        self.fixed=(*self.fixed,val)
        self.finish()

def phase(x,g,bank,expect):
    n=len(x)
    h=x>>8
    assert (h[:,1:]>=h[:,:-1]).all()
    M=np.zeros((n,50),dtype=np.uint8)
    M[np.arange(n)[:,None],h+np.arange(35)]=1
    assert (M.sum(axis=1)==35).all()
    inputs=[packer(col) for col in M.T[:49]]
    for i in range(35):inputs.extend(plane(x[:,i]&255,8)+plane(g[:,i],12))
    assert len(inputs)==749
    c=Signs(n,inputs)
    H=c.init[:49]
    last_value=packer(M[:,49])
    wire49=c.allocate(last_value)
    for w in H:c.cx(w,wire49)
    c.flip(wire49);c.release(wire49)
    R=[c.allocate() for _ in range(16)]
    c.flip(R[0])
    low=[j for j in range(1,128) if j&(j-1)]
    high=[j for j in range(1,16) if j&(j-1)]
    for i in range(35):
        for j in range(15):c.neg_swap(H[i+j],R[j],R[j+1])
        for j in range(16):assert c.read(R[j])==packer(h[:,i]==j)
        start=49+20*i
        E=c.init[start+8:start+20]
        lo={1<<j:c.init[start+j] for j in range(7)}
        c.zeta_wires(R)
        for mask in reversed(high):
            a=mask&-mask
            c.undo(R[mask],R[mask^a],R[a]);R[mask]=None
        c.flip(R[0]);c.release(R[0]);R[0]=None
        hb=[c.init[start+7],R[1],R[2],R[4],R[8]]
        for k in low:
            a=k&-k
            lo[k]=c.product(lo[k^a],lo[a],"low")
        L=[c.read(lo[j]) for j in range(1,128)]
        visited=[]
        def apply(mask,parent=None):
            visited.append(mask)
            offset=128*mask
            for b,w in enumerate(E):
                p=c.product(parent,w,"high_times_g") if mask else w
                coeff=bank[b]
                acc=coeff[offset]
                for j,v in enumerate(L,1):acc^=coeff[offset+j]&v
                c.phi^=c.read(p)&acc
                c.count["Z_IF_M"]+=1
                c.count["CZ_IF_M"]+=127
                if mask:c.undo(p,parent,w)
        apply(0)
        for b in range(5):apply(1<<b,hb[b])
        for a in range(4):
            for b in range(a+1,5):
                m2=(1<<a)|(1<<b)
                w2=c.product(hb[a],hb[b],"pair")
                apply(m2,w2)
                for d in range(b+1,5):
                    m3=m2|(1<<d)
                    w3=c.product(w2,hb[d],"triple")
                    apply(m3,w3)
                    if d<4:
                        c.undo(w2,hb[a],hb[b])
                        for e in reversed(range(d+1,5)):
                            m4=m3|(1<<e)
                            w4=c.product(w3,hb[e],"quartic")
                            apply(m4,w4)
                            if m4==15:
                                assert (a,b,d,e)==(0,1,2,3)
                                c.hold(w3,"p3")
                                w5=c.product(w4,hb[4],"quintic")
                                apply(31,w5)
                                c.undo(w5,w4,hb[4])
                                c.hold(w4,"p4")
                            else:c.undo(w4,w3,hb[e])
                        w2=c.product(hb[a],hb[b],"pair_again")
                        if m3==7:
                            c.settle("p3",w2,hb[d])
                            w3=c.product(w2,hb[d],"triple_again")
                            c.settle("p4",w3,hb[3])
                    c.undo(w3,w2,hb[d])
                c.undo(w2,hb[a],hb[b])
        assert sorted(visited)==list(range(32)) and not c.held
        for k in reversed(low):
            a=k&-k
            c.undo(lo[k],lo[k^a],lo[a])
        R[0]=c.allocate();c.flip(R[0])
        for mask in high:
            a=mask&-mask
            R[mask]=c.product(R[mask^a],R[a],"pointer")
        c.zeta_wires(R)
        for j in range(16):assert c.read(R[j])==packer(h[:,i]==j)
    for j in range(15):
        a=c.read(H[34+j]);payer=a
        c.count['Z_IF_HMR']+=1
        for k in range(j+1,16):
            payer^=a&c.read(R[k])
            c.count['CZ_IF_HMR']+=1
        c.hmr(R[j],payer)
    c.restore_marker(wire49,R[15],last_value)
    assert c.phi==expect
    assert c.size==876 and c.classical_extra==2
    assert c.delayed==70
    price=c.count["CSWAP"]+c.count["CCX"]
    assert price==19215 and c.count["HMR"]==18705
    return dict(boundary_Q=750,peak_Q=c.size,T=price,ops=dict(c.count),products=dict(c.products),
                classical_bits=49152+c.classical_extra,delayed_HMR=c.delayed)

def run(quick=False):
    start=time.monotonic()
    rng=np.random.default_rng(prior['seed'])
    p=weights();virtual=np.argsort(exp)
    logs=[];neg=0
    rows=prior["cohorts"] if not quick else [{"n":48,"directed":False}]
    for batch,record in enumerate(rows):
        assert psutil.Process().memory_info().rss<194000000
        n=record['n']
        k=np.array(list(range(36))+[35]*4) if record['directed'] else rng.choice(36,size=n,p=p)
        a=np.stack([rng.choice(4095,size=35,replace=False)+1 for _ in range(n)]).astype(np.uint16)
        a[np.arange(35)>=np.asarray(k)[:,None]]=0
        a.sort(axis=1)
        e=rng.integers(1,4096,a.shape,dtype=np.uint16)
        e[a==0]=0
        if record['directed']:
            a[-4:]=np.array([np.arange(1,36),np.arange(4061,4096),np.arange(35)*117+1,np.arange(110,145)])
            e[-4:]=np.array([np.full(35,1),np.full(35,4095),1<<(np.arange(35)%12),np.arange(1,36)])
        data_hash=hashlib.sha256(a.tobytes()+e.tobytes()).hexdigest()
        M,target=neon["make_mask_bank_and_ref_phase"](rng,a,e)
        if not record['directed']:neg+=target.bit_count()
        digest=neon["table_digest"](M,n)
        if not quick:
            assert digest==record['mask_bank_sha256']
            assert data_hash==record['support_and_values_sha256']
        x=exp[a];g=scale["boundary"](a,e,keep_s0=False)
        ix=np.argsort(x,axis=1)
        x=np.take_along_axis(x,ix,axis=1);g=np.take_along_axis(g,ix,axis=1)
        aux=Counter()
        scale["masks"](M,aux)
        for col in M:col[:]=[col[j] for j in virtual]
        neon['anf_transform_bank'](M)
        r=phase(x,g,M,target)
        if record["directed"] or quick:
            # An additional run shuffles positions inside each bin while leaving masks unchanged.
            shuffle=np.argsort(100*(x>>8).astype(np.int32)+np.arange(34,-1,-1),axis=1)
            assert phase(np.take_along_axis(x,shuffle,axis=1),np.take_along_axis(g,shuffle,axis=1),M,target)==r
        neon['anf_transform_bank'](M,True)
        for col in M:col[:]=[col[j] for j in exp]
        scale["masks"](M,aux,True)
        assert neon["table_digest"](M,n)==digest
        aux['BIT_INVERT_IF']+=2*12*12*2048
        aux['BIT_STORE0']=14
        r["ops"].update(aux)
        if batch==0:ledger=r
        assert ledger==r
        logs.append(dict(n=n,directed=record['directed'],mask_bank_sha256=digest,support_and_values_sha256=data_hash))
        M.clear();del M;gc.collect()
        print("VERIFIED phase16",batch,n,"peak",psutil.Process().memory_info().peak_wset,flush=True)
    print("VERIFIED",ledger)
    if quick:return
    assert logs==prior["cohorts"] and neg==prior['negative_target_signs_random']
    info=dict(scope="16 bins, power basis positions and scaled values, all 4095 independent classical masks per weighted input.",
        weighted=102400,directed=40,directed_same_masks_permuted_again=40,cohorts=logs,negative_signs=neg,
        HMR_coefficients_weighted=102400*ledger['ops']['HMR'],phase_errors=0,restoration_errors=0,
        unpaid_HMR=0,ledger=ledger,seconds=round(time.monotonic()-start,3),peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (root/'receipts'/'phase16.json').write_text(json.dumps({"VERIFIED":info},indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":run('--quick' in sys.argv)
