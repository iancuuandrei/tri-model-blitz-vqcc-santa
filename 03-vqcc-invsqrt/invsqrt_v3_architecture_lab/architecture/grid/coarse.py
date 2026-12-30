"""Quantize at the comparison, before phase synthesis."""
from pipeline import *
def coarse(drop,low):
    return lambda x,k,q,d,g:(grid_direct(g,d,3,drop=drop)<<drop)+low
if __name__=='__main__':
    for drop,low in [(2,2),(1,1),(1,0),(2,1)]:
        print(drop,low,flush=True)
        s=phase(coarse(drop,low))
        save(f'phase3_{drop}_{low}.json',s)
