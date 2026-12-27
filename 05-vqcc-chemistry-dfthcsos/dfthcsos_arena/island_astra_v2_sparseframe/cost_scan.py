"""Rank and resource controls. No circuit is simulated by this script."""
import json, math, itertools
from pathlib import Path
import numpy as np
from dfthcsos.verify import heuristic_costs

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "island_neon_real_femoco"
BITS = (7, 8, 9, 10)
JS = (1, 3, 5, 15)

def tail_bounds(e):
    # The best PSD matrix of rank k keeps only the k largest positive modes.
    ev = np.sort(e[e>0])
    neg2 = np.sum(e[e<0]**2)
    return np.sqrt(np.r_[np.cumsum(ev**2)[::-1], 0.] + neg2)

def model(r, b, c, bits, j, fixed=None):
    rows = 76+r*b
    sel = (rows-1).bit_length()
    if fixed is None:
        fixed = heuristic_costs(76,r,b,c,bits)
    # Ordinary unary iteration uses sel-1 ancilla and rows-2 ANDs per batch.
    peak = 2*sel-1+j*bits
    t = 2*math.ceil(75/j)*(rows-2)
    q = fixed['persistent_qubits']+j*bits+max(sel-1, fixed['temporary_qubits'])
    return dict(brot=bits, J=j, selection=sel, rows=rows,
                T_angles=t, peak_unary_Q=peak, Q_total=q,
                public_fits=sel+j*bits<=128, unary_fits=peak<=128,
                T_total=fixed['toffoli']+t, **fixed)

def grid():
    for r,b,c in itertools.product(range(1,7), (60,96,124,140,180,240,280,300,320,380,436,450), (60,96,128,160,192,240,280,300,320)):
        yield 'near_thc',r,b,c
    for r,b,c in [(10,20,32),(12,16,28),(16,16,22),(8,24,42),(16,16,16),(32,8,16),(20,10,20),(24,16,21),(32,12,20),(24,12,24),(20,16,24),(32,16,16),(40,12,16),(40,8,12),(64,8,16)]:
        yield 'small',r,b,c
    for r,b,c in itertools.product((80,96,120,128,160,192,240,256,280,290,300,320), (8,10,12,14,15,16),range(1,5)):
        yield 'near_df',r,b,c
    for c in (28,29,30,31,32,36,60):
        yield 'sample_shape',65,60,c

def run():
    import csv
    eigs = np.load(CACHE/'femoco_h2s_eigs.npz')['all_eigs']
    tails = tail_bounds(eigs)
    first = {str(th):int(np.flatnonzero(tails<=th)[0]) for th in (.020,.0185)}
    print('min ranks',first)
    d = dict(min_psd_rank=first, negative_floor_Ha=float(tails[-1]), by_regime={}, examples=[])
    with open('shape_costs.csv','w',newline='') as f:
        writer=None
        for regime,r,b,c in grid():
            bound = float(tails[min(r*min(b,c),len(tails)-1)])
            rec = dict(regime=regime,R=r,B=b,C=c,RBC=r*b*c,rank_cap=r*min(b,c),error2_bound=bound)
            counters = d['by_regime'].setdefault(regime,dict(shapes=0,rank_excluded=0))
            counters['shapes']+=1
            counters['rank_excluded']+=int(bound>.020)
            for bits in BITS:
                h = heuristic_costs(76,r,b,c,bits)
                for j in JS:
                    row = dict(**rec,**model(r,b,c,bits,j,h))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    if bits==9 and j==5 and (r,b,c) in [(1,280,320),(1,320,320),(2,180,160),(3,124,128),(4,96,96),(5,60,60),(6,60,60),(10,20,32),(12,16,28),(16,16,22),(8,24,42),(32,8,16),(32,16,16),(80,8,4),(160,12,2),(320,16,1),(320,16,4)]:
                        d['examples'].append(row)
                        print(r,b,c,'floor',bound,'Q',row['Q_total'],'T',row['T_total'])
    print(d['by_regime'])
    Path('costs.json').write_text(json.dumps(d,indent=2)+'\n')

if __name__ == '__main__':
    run()
