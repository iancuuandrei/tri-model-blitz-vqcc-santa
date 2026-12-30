# SPDX-License-Identifier: Apache-2.0
"""Use the actual controlled gate prefix as the central state of a full
decoder test. The continuation, selectors and nonregular paths are words."""
from local7 import *
import fixed,combined
from path35 import transfer,advance
from involution import emit,recover,end
from rows35 import wire_layout,pack
from hwalk import peel_one

CUTS=tuple(range(9,35,2))
def choose(s,stop):
    # Test selector from current raw S, without the stored control.
    n=s.shape[1];i=np.arange(n)
    d=homogeneous(n);q=d[:0];e=s[:2*stop]
    for _ in range(stop):
        ok=e[0]!=0;i=i[ok]
        if not len(i):break
        d,q,e=ag.forward(d[:,ok],q[:,ok],e[:,ok],1)
    out=np.zeros(n,bool);out[i]=True
    return out

def from_exit(z,k):
    # At cut 9 after the logical return. Small or nonregular trajectories
    # are distinguished by a zero constant on the previous row.
    idx=np.flatnonzero(k==9)
    a,b,_=ag.decode(z[:19,idx],9)
    for _ in range(9):
        ok=b[0]!=0;idx=idx[ok]
        if not len(idx):break
        a,b,_=peel_one(a[:,ok],b[:,ok],1)
    sel=np.zeros(len(k),bool);sel[idx]=True
    return sel

def branch(z,lev,selected,back,stats):
    off=~selected
    if not off.any():return
    w=z[:,off];q=lev[off]
    advance(w,q,0,9,back,stats)
    z[:,off]=w;lev[off]=q

def check_words(raw,flag,name,quick):
    _,steps=wire_layout()
    ids=[v[0]//12 for v in sum(steps[9][:2],[])]
    stats=collections.Counter();hs=Hs('D_K','raw_frame','pk')
    for pos,u in pieces(raw,4096):
        sl=slice(pos,pos+u.shape[1]);on=flag[sl]
        z=u.copy()
        lev=9*on.astype(np.int32)
        z[:,on]=ag.encode(u[ids[:10]][:,on],u[ids[10:]][:,on],u[19:,on])
        stats['jump_1']+=9*pop(on)
        branch(z,lev,on,False,stats)
        stats['prefix_inactive']+=pop(~on)
        stats['off_reaches_9']+=pop((~on)&(lev==9))
        for k in CUTS:
            transfer(z,lev,k,False,stats)
            advance(z,lev,k,k+2,False,stats)
        result=emit(z)
        D=mul(result[:36],I[result[35]])
        pk=stress.divide(prod(end.P2,result[36:]),D)[1]
        y=recover(result);deg=degree_code(y[1:])
        for k in CUTS[::-1]:
            advance(y,deg,k,k+2,True,stats)
            transfer(y,deg,k,True,stats)
        restored=from_exit(y,deg)
        branch(y,deg,restored,True,stats)
        # Rebuild the exact physical state prior to the gate adjoint.
        a,b,e=ag.decode(y[:,restored],9)
        out=y.copy()
        out[np.ix_(ids,np.flatnonzero(restored))]=np.vstack((a,b))
        eq(restored,on);eq(out,u)
        for h,x in zip(hs.values(),(result,u,pk)):h.update(canonical_bytes(x))
    dig=hexes(hs)
    if not quick:
        r=rec6('chain')['VERIFIED']['cohorts'][name]
        assert dig['D_K']==r['hashes']['D_K'] and dig['pk']==r['pk_sha']
        for k in r['stats']:
            if k.startswith('jump_'):assert stats[k]==r['stats'][k]
    print('VERIFIED',name,len(flag),pop(flag),stats['off_reaches_9'],dig['D_K'],flush=True)
    return dict(rows=len(flag),active=pop(flag),hashes=dig,statistics=dict(stats),failed=0)

def main():
    check6()
    src=data6();quick='--fast' in sys.argv
    if quick:src=src[-1090:]
    z,c0,h=fixed.refs(src)
    ctrl=np.zeros(len(src),bool);c7=ctrl.copy()
    for pos,u in pieces(z,4096):
        sl=slice(pos,pos+u.shape[1]);ctrl[sl]=choose(u[1:],9);c7[sl]=choose(u[1:],7)
    eq(ctrl,c0);assert not (ctrl&~c7).any()
    cohorts={'small':slice(None)} if quick else {k:COHORTS[k] for k in ('directed','historical','weighted')}
    stats={}
    def hook(s,words):
        a=np.zeros((len(z),71),np.uint16)
        for i,reg in enumerate(words):
            for j,wire in enumerate(reg):
                data=np.frombuffer(s.v[wire].to_bytes((len(z)+7)//8,'little'),np.uint8)
                a[:,i]^=np.unpackbits(data,bitorder='little',count=len(z)).astype(np.uint16)<<j
        assert pack(a.T)==s.v[:852]
        for tag,sl in cohorts.items():
            stats[tag]=check_words(a[sl],ctrl[sl],tag,quick)
    gates=fixed.test((z,ctrl,h),'prefix',combined.Combined(False),continuation=hook)
    if quick:return
    assert gates==rec7('combined')['VERIFIED']['prefix'] and pop(c7^ctrl)==59
    done7('chain',dict(cohorts=stats,control_difference=pop(c7^ctrl),
        different_by_cohort={k:pop(c7[sl]^ctrl[sl]) for k,sl in cohorts.items()},
        gate_program='combined.prefix',gate_output=gates['output_sha'],scope='Real simulated prefix connected to word fallback, continuation, direct terminal and inverse. Both selector values reconstructed from their current inputs. Same gates as combined, no duplicate signs counted.'),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False,
            missing=['gate control and skip paths','later physical interfaces','Chien connection and terminal cost']))
if __name__=='__main__':main()
