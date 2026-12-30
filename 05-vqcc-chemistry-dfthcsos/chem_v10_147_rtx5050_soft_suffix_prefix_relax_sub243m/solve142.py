# Modified for V10-147. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Constrained FeMoCo search. All transformed tables are exported for replay."""
import guard142
import time,os,json,sys,ctypes as ct,threading,traceback
from pathlib import Path
import math142 as alg
from followers import Grid,Problem,costs,reorder,cpu,t,gpu,flush,stats,co,re,STEP,linear_sum_assignment
from common import np,ROOT,log,sha,save,peak
from shared_residue import parity
from table import audit,export
from orientation import frame
from v9_lock import Lock
import v9_lock
from snapfix135 import monotone
from functools import lru_cache
v9_lock.Native=lru_cache(None)(v9_lock.Native)
clock=time.monotonic
origin=clock()
start=origin-sum(json.loads(x.read_text())["seconds"] for x in Path("receipts").glob("device_*.json"))
stop_evt=threading.Event()
def monitor():
    lib=ct.WinDLL("nvml.dll")
    assert lib.nvmlInit_v2()==0
    device=ct.c_void_p()
    assert lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(device))==0
    mem=(ct.c_ulonglong*5)();mem[0]=(2<<24)+40
    assert lib.nvmlDeviceGetMemoryInfo_v2(device,mem)==0
    assert mem[4]==0 and mem[3]>=5200<<20,mem[4]
    def check():
        worst=0
        floor=2**50
        count=0
        while True:
            if lib.nvmlDeviceGetMemoryInfo_v2(device,mem)!=0:os._exit(65)
            worst=max(worst,mem[4]);floor=min(floor,mem[3]);count+=1
            if count%30==1 or stop_evt.is_set():
                save('receipts/device_'+str(os.getpid())+'.json',dict(peak_used=worst,min_free=floor,samples=count,peak_rss=peak(),seconds=clock()-origin))
            if worst>(2000<<20) or floor<(2400<<20) or peak()>=1100000000:os._exit(66)
            if stop_evt.wait(.1):break
        save('receipts/device_'+str(os.getpid())+'.json',dict(peak_used=worst,min_free=floor,samples=count,peak_rss=peak(),seconds=clock()-origin))
        lib.nvmlShutdown()
    th=threading.Thread(target=check,daemon=True)
    th.start()
    return th
def load(path):
    with np.load(path,allow_pickle=False) as z:
        w=z['W']
        return z['angle_words'].astype('u1'),z['tree_edges'].astype(int),w,z['H2_I']-w.sum(1)
def mask(layout):
    return np.repeat(np.isin(np.arange(15),[b for j in layout for b in (j-1,j)]),5)
def check(q,car,layout):
    assert np.array_equal(parity(q),np.tile(car,(1,15)))
    ranks=alg.verify_layout_ranks(q,layout)
    for j,spec in layout.items():
        prev,nxt=q[:,j*5-5:j*5],q[:,j*5:j*5+5]
        L=len(alg.contract_general(prev^nxt)[4])
        assert L<=spec[2],(j,spec,L)
    return ranks
def passing(m):
    return m['E_gap']>3.914898 and m['Lambda']>49 and m['E_gap']<2*m['Lambda'] and max(m['e1_mHa'],m['e2_mHa'])<=20
def price(n,layout,lam):
    table=json.loads(Path('price_table_car5_bonus.json').read_text())[str(n)]
    ccx=[table['B0_car5']['exp']]+[table['B1_dense_car5']['exp']]*14
    for j,(_,m,L) in layout.items():ccx[j]=table[f'L{L}_m{m}_car5']['exp']
    return dict(status='PROJECTED',ccx=ccx,total=sum(ccx),score=lam*405*((6245 if n==1473 else 6100)+2*sum(ccx)))
def cluster(q,e,w,h,car):
    # Evaluate each legal assignment into each 16-address bank under its eventual gauge.
    # Rotate to 32 hypothetical gauges, then fit a common balanced syndrome per lane/bank.
    n=len(q);r,b,c=w.shape
    gauges=np.unique(car,axis=0)
    cube=np.stack([frame(q,e,np.tile(row,(1,15))*64)[0] for row in gauges])
    Ix=(1<<np.arange(5))
    ids=np.zeros(32,int);ids[gauges@Ix]=np.arange(len(gauges))
    idrow=ids[car@Ix]
    bank=np.arange(n)//16
    order=np.arange(n)
    blocks=[order[:76].copy()]+[order[76+i*b:76+(i+1)*b].copy() for i in range(r)]
    dims=[]
    for j,weight in [(14,1.),(12,.47),(10,.21)]:
        left=np.arange(j*5-5,j*5)
        hh=h[:,left]+h[:,left+5]
        heavy=hh.sum(0).argmax()
        for lane,k in enumerate(left):
            kl=2 if lane==heavy else 3
            lut=alg._build_balanced_lut(kl)
            z=(cube[:,:,k]^cube[:,:,k+5])&63
            sx=np.empty(64,int);sx[lut]=np.arange(1<<kl)[:,None]
            syndrome=sx[z].astype('u1')
            mass=np.minimum(h[:,k],h[:,k+5])
            wt=weight*np.sqrt(mass/(np.quantile(mass,.91)+1e-22)).clip(.0001,5)
            dims.append((syndrome,wt,kl))
    errs=[]
    for iteration in range(7):
        loss=np.zeros((n,len(bank[::16])))
        for sy,wt,kl in dims:
            actual=sy[idrow,order]
            freq=np.zeros((len(bank[::16]),1<<kl))
            np.add.at(freq,(bank,actual),wt[order])
            goal=freq.argmax(1)
            loss+=wt[:,None]*(sy[idrow[::16]].T!=goal)
        errs.append(float(loss[order,bank].sum()))
        for rows in blocks:
            costs=loss[rows[:,None],bank[rows]]
            order[rows]=rows[linear_sum_assignment(costs.T)[1]]
    assert sorted(order)==list(range(n)) and np.all((order[76:]-76)//b==np.arange(n-76)//b)
    assert errs[-1]<=errs[0]+1e-9
    return order,w.reshape(-1,c)[order[76:]-76].reshape(w.shape),errs
def prep(p,name):
    src=Path('inputs/'+name+'.npz')
    receipt=json.loads(Path('receipts/'+name+'.raw.json').read_text())
    assert receipt['sha256']==sha(src) and receipt['chemistry_pass']
    q,e,w,o=load(src)
    u=co.decode(q,e)
    grid=Grid(p,q[76:],w,e);g,h=costs(grid,q[:76],o);del grid
    q,e,g,h=reorder(q,e,g,h)
    car=alg.make_car5_rows(len(q))
    order,w,errs=cluster(q,e,w,h,car)
    q=alg.canonicalize_with_car5(u[order],e,car)
    diff=float(np.abs(1-np.abs((u[order]*co.decode(q,e)).sum(1))).max())
    assert diff<1e-11
    ranks=check(q,car,{})
    planted=[len(alg.detect_invariant_controls(q[:,j*5-5:j*5],q[:,j*5:j*5+5])['planted_high_masks']) for j in range(1,15)]
    assert planted==[5]*14,planted
    m=re.screen(re.rawmodel(e),q,e,w,o)
    assert all(abs(m[k]-receipt[k])<1e-6 for k in ('e1_mHa','e2_mHa'))
    tag=name+'_prep'
    out=export(tag,q,e,w,o,'exports')
    save('receipts/'+tag+'.json',dict(tag=tag,source=sha(src),sha256=sha(out),permutation=order.tolist(),edges=e.tolist(),max_ray_error=diff,clustering=errs,planted=planted,ranks=ranks,metrics=m,projection=price(len(q),{},m['lambda_eff'])))
    log('prep',name=name,ray_error=diff,planted=planted,clustering=errs,**m,**stats())
    flush()
    return out
def projection(q,g,h,car,j,spec,mode,seed):
    kind,m,L=spec
    if kind=='trellis':
        return alg.project_trellis_r2l(q,g,h,car,j,m,mode,seed)
    x=q.copy()
    left=np.arange(j*5-5,j*5)
    v=h[:,left]+(h[:,left+5] if mode=='both' else 0)
    heavy=v.sum(0).argmax()
    for lane,k in enumerate(left):
        kl=2 if lane==heavy or m==20 else 3
        x[:,k],x[:,k+5]=alg.project_balanced_lane_r2l(q[:,k],g[:,k],h[:,k],q[:,k+5],g[:,k+5],h[:,k+5],kl,L,mode)
    return x
def scan(p,src,layout,j,specs,seed=4100):
    q,e,w,o=load(src)
    car=alg.make_car5_rows(len(q));locked=mask(layout)
    assert not locked[(j-1)*5]
    mode='prev_only' if locked[j*5] else 'both'
    grid=Grid(p,q[76:],w,e);g,h=costs(grid,q[:76],o);del grid
    flush()
    raw=re.rawmodel(e)
    options=[]
    for spec in specs:
        tm=clock()
        x=projection(q,g,h,car,j,spec,mode,seed)
        assert np.array_equal(x[:,locked],q[:,locked])
        ranks=check(x,car,{**layout,j:spec})
        m=re.screen(raw,x,e,w,o)
        info=dict(src=src.stem,nb=j,spec=spec,mode=mode,seed=seed,metrics=m,seconds=clock()-tm,m16=ranks[j])
        log('projection',**info,**stats())
        options.append((x,info))
    return options



