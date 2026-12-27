"""Reconcile per-block accounting and actual word changes. Run after the other Round 3 scripts."""
from r3_square import *
from r2_bound import endpoint
def read(n):return json.loads(Path(n+'.json').read_text())
def walsh(g):
    _,_,T=spec(g)
    fits=read('r3_fits')['4p6L2']
    ang=np.array(fits['angles'],np.int64)
    data=load('d4');truth=load('truth');stat=Counter()
    for x in chunks():
        I=idx(x);z=data[I];p=z['p'].astype(np.int64);d=z['d'].astype(np.int64);k=main_k(x,'d4');r=(k>>1)&3
        h=p+((T[(p>>2)&(len(T)-1)]-(r<<(g-2)))>>g)
        u=4*h+r
        y,_=do_div((9<<25)+u,4,d,3,0,'a',True,stat)
        bits,lift,_=masks(((y<<k)+1)>>1,0,2,31,0)
        obs=scatter(bits,ang)+(lift<<61)
        sl=truth[I,1]-abs(obs-truth[I,0])
        stat['bad_at_fixed_angles']+=int((sl<0).sum());stat['n']+=len(sl)
        if sl.min()<stat.get('margin',2**64):stat['margin']=int(sl.min());stat['margin_x']=int(x[sl.argmin()])
    p=np.arange(-(1<<19),(1<<19),dtype=np.int64)
    for r in range(4):
        corr=(T[p&(len(T)-1)]-(r<<(g-2)))>>g
        stat['nonincreasing_edges_over_full_signed_domain']+=int((np.diff(corr)<0).sum())
    return dict(stat,peak=peak())
def account():
    fits=read('r3_fits');binary=read('r3_binary');replay=read('r3_replay');ladder=read('r3_ladder')
    end=endpoint(4,19,9<<25,34,3,2,31)
    out={}
    for key in ['4p6L2','6p432','6p332','6n32','6old33']:
        if key=='4p6L2':
            q=34;crot=fits[key]['charge'];T=570.25+124.25+239.5+4+6
            joint=end['products']-6
            ho=ladder[key]['price']
        else:
            q=35;z=binary[key] if key in binary else replay['B_control_tail']
            crot=z['charge'];T=693.75+z['products'];joint=0
            ho=ladder[key[:3]]['price'] if key.startswith('6p') else replay['B_control_ho']['products'] if key=='6old33' else None
        a=dict(Q=q,fixed=T,rot=crot,fixed_score=(T+crot)*q,room={b:b/q-(T+crot) for b in [48000,52000,55000]},ho=ho,router_increment=joint)
        if ho is not None:a['constructive_score']=q*(T+crot+joint+ho)
        if q==35:a['with_ho_cases']={str(h):q*(T+crot+h) for h in [88,196.1,279]}
        else:a['with_kernel_caps']={str(h):q*(T+crot+h) for h in [251,369,457,647.5]}
        out[key]=a
    out['A_joint_end']=end
    return out
if __name__=='__main__':
    out=account()
    print(out,flush=True)
    for g in [2,3]:
        out['walsh_g'+str(g)]=walsh(g)
        print(g,out['walsh_g'+str(g)],flush=True)
    Path('r3_report.json').write_text(json.dumps(out,indent=2)+'\n')
