"""Prices conditional on the three archived draws, specified lowering and 0-error factor.
Static integration deltas are separated from measured branch counts and scan Monte Carlo.
"""
from r2_base import *
def main():
    raw={x['stage']:int(x['raw']) for x in readcsv(R1/'stages.csv')}
    st={x['stage']:float(x['official_T']) for x in readcsv(R1/'stages.csv')}
    T=sum(st.values());U=st['converter']+st['converter_return'];C=st['chien'];V=T-C-U
    assert abs(T-326578.20045572915)<1e-8
    print('base T, S12, S3, scan',T,V,U,C)
    s=readjson(W/'scan.json');l=readjson(W/'ledger.json')
    p=readcsv(W/'placements.csv');ev=readcsv(W/'events.csv');n=readcsv(W/'nested.csv')
    assert all(int(x['wide_Q'])>=890 for x in p)
    cnt=collections.Counter()
    for x in p:
        if int(x['wide_Q'])<=900:cnt[x['kind']]+=1
    assert cnt==dict(stream=8,inv12=40,phase=14)
    v=collections.defaultdict(float)
    for x in n:
        if x['fn']=='phase_inverse_trace_twelve':
            assert int(x['entry'])+21<=889;v[x['parent']]+=float(x['mean_T'])
    assert len(v)==8 and all(abs(t-62)<1e-9 for t in v.values())
    assert len(ev)==860 and len(n)==1440 and len(p)==185
    def loss(group,kind):
        return sum(float(x['original_T'])-float(x['charged_T']) for x in p if x['kind']==kind and x['stage'].startswith(group))
    bl=loss('converter','reverse_pair');sl=loss('converter','stream');el=loss('extract','stream')
    nl=loss('synthesis','npclose')
    static_S3=dict(inverses=39*7,streams=16*39,hermite=8*(7+17),leaf=24)
    static_S12=dict(gf24=sum(int(x['original_T'])-183 for x in p if x['kind']=='gf24')-1,
            inv12=7-1,phase=14*17,stream=8*39+8*45,npclose=33*17)
    assert sum(static_S12.values())==1840 and sum(static_S3.values())==1113
    a=readjson(W/'probe_889.json');b=readjson(W/'probe_900.json')
    stagecost=lambda P,G:sum(t for k,t in P.items()if k.split('_')[0]in G)
    def split(P):
        return [stagecost(P,('extract','terminal','synthesis')),stagecost(P,('converter',)),P['chien']]
    aa=split(a['stage']);bb=split(b['stage']);prior=split(raw)
    sub=lambda x,y:[i-j for i,j in zip(x,y)]
    print('source totals',prior,aa,bb,'A saved vs raw #47',sub(prior,aa),'B vs A',sub(aa,bb))
    print('S12',static_S12,'S3',static_S3)
    print('changed branch ceilings',bl,sl,el,nl)
    goal=[304.332,300,299,290,270]
    def priced(q,T,name,stages=None):
        def target(g):return g*1e9/(R*q*q)
        return dict(model=name,Q=q,mean=T,scoreB=score(q,T),stages=stages,
            strict_savings={g:max(0,math.floor(T-target(g))+1) for g in goal})
    data=[priced(889,T,'47', [V,U,C])]
    for cut in (542,543):
        va=V-(cut-104)-18-4.5;ua=U-104-63-3;ca=C-s['original']['sample'][2]
        data.append(priced(889,va+ua+ca,'A'+str(cut),[va,ua,ca]))
        # Q900 can restore the standard 23-T ladder. Debit every lost skip on swapped streams
        # and the synthesis closings, even before guards on the new masks are reapplied.
        vb=va-sum(static_S12.values())-4.5+el+nl
        ub=ua-sum(static_S3.values())+sl+bl;cb=C-s['old14_minus_wide25'][1]
        data.append(priced(900,vb+ub+cb,'B'+str(cut),[vb,ub,cb]))
    # Intentionally generous comparisons. Do not mix the 441 or 104 into them again.
    for us in (U-2001-63-3,82789):
        parts=[188623-18-9,us,cb]
        data.append(priced(900,sum(parts),'unsubstantiated_51'if us>83000 else 'grant_M28_S3',parts))
    target=304.332e9/(R*900**2)
    data.append(priced(900,189703+82789+cb,'M28_stages_plus_our_scan',[189703,82789,cb]))
    for d in data:print(d)
    m=dict(R=R,threshold_889=304.332e9/(R*889**2),threshold_900=target,rounded_public=score(900,315395.8),
           max_mean_per_102400=(math.ceil(target*N)-1)/N,V23_implied=315395.8-189703-82789,
           implied_gap=U-2001-82789,old_fits_at_900=cnt,
           groups=['S1+S2','S3','Chien'],losses=dict(hermite=bl,converter=sl,extract=el,npclose=nl),
           extra_B_S12=static_S12,extra_B_S3=static_S3,raw=[prior,aa,bb],models=data)
    print('breakpoint',m['threshold_900'],m['max_mean_per_102400'])
    dump('prices.json',m)
if __name__=='__main__':main()
