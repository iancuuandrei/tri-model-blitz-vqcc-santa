"""Integrated stage receipts. No assumptions that projected rows pass."""
from common import *
from pebbles import flow
def snap(name):return load(HERE/(name+'.json'))
def main():
    cc=snap('lift');asym=snap('asymmetric');lt=snap('lowtag')
    low=cc['p20']['low'];pr=cc['predecrement'];rec=cc['recover']
    sweep={}
    for name,q,c,h in [('kg',35,asym['kg']['round_trip'],asym['kg']['HMR']),
                   ('dirty',35,asym['dirty']['round_trip'],asym['dirty']['HMR']),
                   ('kg1',34,200,26),('dirty1',34,368,24)]:
        sweep[name]={'Q':q,'CCX_eq':2*(low['CCX']+pr['CCX'])+c+rec['CCX'],'HMR':2*(low['HMR']+pr['HMR'])+h+2+rec['HMR']}
    # The complete DD6 HO lives between two fixed front/back interfaces.
    # Alternative K placements: publish on two extra wires, or ghost, or
    # explicitly XOR-erase. The Q numbers here include the contracted MAIN gap.
    E=[('start','haveP',35,693.75,'front paired'),('haveP','low',34,2*(low['CCX']+pr['CCX']),'LOW paired')]
    for key,v in sweep.items():
        E.append(('low','lifted',v['Q'],v['CCX_eq']-rec['CCX']-2*(low['CCX']+pr['CCX']),key+' paired'))
    E += [('lifted','live',33,0,'keep K'),('lifted','HMR',33,0,'ghost K'),('lifted','paid',34,rec['CCX'],'erase K by table'),
          ('live','done',37,561.5,'gap with K'),('HMR','release',35,561.5,'gap after measurement'),
          ('paid','release',35,561.5,'gap after explicit erasure'),('release','done',34,rec['CCX'],'rematerialize K and pay phase if owed')]
    hy={q:flow(E,q) for q in range(30,38)}
    # Sub-52 comparator. Exact for the fixed 6p332 contracted ledger only.
    for q,r in hy.items():
        if r:r.update(Q=q,score_scenario=q*(r['products']+227.448881))
    # A reversible d-assisted erasure enabled as a local optional excursion:
    # V=U>>1, d. Zero U[0] and restore it from V,d. This does not pretend
    # that the old MAIN can consume truncated V.
    b=lt['rounded_assist']['both']
    opt={key:dict(Q=v['Q'],CCX_eq=v['CCX_eq']+2*b['CCX'],HMR=v['HMR']+2*b['HMR']) for key,v in sweep.items()}
    bills=dict(lift_with_ghost=sweep,optional_d_roundtrip=opt,hybrid_edges=E,hybrid_schedule=hy,
        maxHO52k_DD6=52000/35-1255.25-227.448881,maxHO55k_DD6=55000/35-1255.25-227.448881,
        repaired_div_charge=price(155757262,33,1),no_scratch_DIV_score_floor=44*(1149.5+price(17348404,33,1)))
    print(sweep,opt,hy)
    dump('account',bills,[HERE/(p+'.json') for p in ['lift','lowtag','asymmetric','pebbles']]+[HERE/'pebbles.py'])
if __name__=='__main__':main()
