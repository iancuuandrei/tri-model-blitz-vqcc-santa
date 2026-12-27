"""Check two independent spectral obstructions and a fixed-shift score bound."""
import csv,json,math
from pathlib import Path
import numpy as np
from mathframe import N,P,Q,D,S,reference,CACHE

def realignment(t,sign):
    # Z_ik,jl = T_ij,kl. Resolve the simultaneous exchange ik <-> ki,
    # jl <-> lj symmetry in an orthonormal basis. Form one sector at a time.
    ii,jj=np.tril_indices(N,k=0 if sign==1 else -1)
    f=np.where(ii==jj,1.,np.sqrt(2.))
    lut=np.empty((N,N),int)
    lut[P,Q]=lut[Q,P]=np.arange(D)
    y=t/S[:,None]/S[None,:]
    z=np.empty((len(ii),len(ii)))
    for row,(i,k) in enumerate(zip(ii,jj)):
        z[row]=.5*f[row]*f*(y[lut[i,ii],lut[k,jj]]+sign*y[lut[i,jj],lut[k,ii]])
    assert np.max(abs(z-z.T))<1e-12
    e=np.linalg.eigvalsh(z)
    return np.r_[np.cumsum(np.sort(e**2))[::-1],0.]

def crossed(r,b,sp,sm):
    pos=min(r*b*(b+1)//2,len(sp)-1)
    neg=min(r*b*(b-1)//2,len(sm)-1)
    return float(np.sqrt(sp[pos]+sm[neg]))

def trace_witness(t,b):
    a=(P==Q).astype(float)
    return max(0.,float(a@t@a-b*np.trace(t))/math.sqrt(N*N-2*b*N+b*b*D))

def ky_fan_witness(t):
    a=(P==Q).astype(float)
    tr=float(a@t@a)
    e=np.load(CACHE/'femoco_h2s_eigs.npz')['all_eigs'][::-1]
    top=np.cumsum(e)
    def bound(r,b):
        rank=min(r,len(e))
        return max(0.,(tr-b*float(top[rank-1]))/math.sqrt(N*N+b*b*rank))
    return bound

def analytic_floors(eff):
    # AM-GM and the integer rounding are detailed in README.md.
    outer=math.ceil(72+2*math.sqrt(366*19)-19+2*math.sqrt(366)-1+39)
    inner=math.ceil(2*math.sqrt(290*11*15)+2*math.sqrt(290*11)+91+32)
    t=outer+inner+1950
    q=40+33+7+236
    return dict(min_outer=outer,min_inner=inner,min_T=t,min_Q_if_k_ge_4=q,
                any_shape_brot_ge_7=eff*min(t*q,131072*80),
                pure_thc_box=eff*min((290*19+320+1950)*390,(290*10+640+2550)*712))

def run():
    t,_,g=reference()
    L=math.sqrt(-g*3.914898)
    if Path('realigned.npz').exists():
        with np.load('realigned.npz') as data:
            sp=data['plus'];sm=data['minus']
    else:
        sp=realignment(t,1);sm=realignment(t,-1)
        np.savez('realigned.npz',plus=sp,minus=sm)
    assert np.isclose(sp[0]+sm[0],np.sum(t*t),rtol=5.e-13,atol=1.e-14)
    print('min ranks',np.flatnonzero(sp<.02**2)[0],np.flatnonzero(sm<.02**2)[0], 'lambda',L)
    summary=dict(shift=-g,lambda_eff_floor=L,threshold=1.3e8,
                 max_TQ_under_target=int(1.3e8/L),sector_ranks=[int(np.flatnonzero(s<.02**2)[0]) for s in [sp,sm]],regimes={},examples=[])
    summary['analytic_score_bounds']=analytic_floors(L)
    witnesses={b:trace_witness(t,b) for b in range(1,11)}
    summary['trace_bounds']=witnesses
    ky=ky_fan_witness(t)
    summary['min_groups_by_B']={b:next(r for r in range(1,D+1) if ky(r,b)<=.02) for b in range(10,17)}
    # Unary costs and the zero-ANGLE lower bounds are distinct columns.
    with open('shape_costs.csv',newline='') as f,open('resource_bounds.csv','w',newline='') as out:
        wr=None
        for row in csv.DictReader(f):
            r,b,c,bits,j=[int(row[k]) for k in ['R','B','C','brot','J']]
            bc=crossed(r,b,sp,sm)
            bt=witnesses.get(b,0.)
            bk=ky(r,b)
            bound=max(bc,bt,bk,float(row['error2_bound']))
            sf=L*int(row['toffoli'])*(int(row['qubits'])+j*bits)
            status='rank' if bound>.02 else ('width' if row['public_fits']=='False' else ('score' if sf>=1.3e8 else 'open'))
            rec={k:row[k] for k in ('regime','R','B','C','RBC','brot','J','public_fits','rank_cap','error2_bound')}
            rec.update(realigned_bound=bc,trace_bound=bt,ky_fan_bound=bk,zero_angles_score_lower=sf,screen=status)
            if wr is None:wr=csv.DictWriter(out,fieldnames=list(rec));wr.writeheader()
            wr.writerow(rec)
            key=row['regime']
            d=summary['regimes'].setdefault(key,dict(shapes=0,rank_excluded=0,rank_or_score_excluded=0,open_settings=0,best_unexcluded=None))
            if bits==7 and j==1:
                d['shapes']+=1;d['rank_excluded']+=int(bound>.02)
            if status=='open':d['open_settings']+=1
            if status in ('open','score') and (d['best_unexcluded'] is None or sf<d['best_unexcluded']['zero_angles_score_lower']):
                d['best_unexcluded']=rec
            if (r,b,c) in [(1,280,320),(1,320,320),(1,436,320),(5,60,60),(10,20,32),(32,16,16),(40,8,12),(320,16,1),(65,60,31)] and j==1 and bits in (7,9,10):
                summary['examples'].append(rec)
    with open('resource_bounds.csv') as f:
        allowed={}
        for row in csv.DictReader(f):
            if row['screen']=='open':allowed.setdefault(row['regime'],set()).add(tuple(row[k] for k in ('R','B','C')))
        for key,d in summary['regimes'].items():d['rank_or_score_excluded']=d['shapes']-len(allowed.get(key,()))
    print(summary['regimes'])
    Path('bounds.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':run()
